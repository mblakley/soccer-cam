"""Schema-driven config editor at ``/config``.

Walks the Pydantic ``Config`` model on each request, renders one
``<fieldset>`` per section with one input per scalar field, and on POST
validates with ``Config.model_validate(...)`` + persists with
``save_config(...)``. Replaces the PyQt6 config UI as users move to the
web app.

Scope: scalar fields (``str``, ``int``, ``float``, ``bool``,
``Optional[X]`` thereof). List + dict fields (per-team configs,
playlist maps, plugin signing keys) are intentionally skipped in v1 —
they need richer editors that ship with the wizard rebuild.
"""

from __future__ import annotations

import html
import logging
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ValidationError

from video_grouper.pipeline import tracking_choice
from video_grouper.utils import video_folder
from video_grouper.utils.config import (
    Config,
    config_needs_onboarding,
    load_config,
    save_config,
)
from video_grouper.web import (
    camera_edit,
    camera_names,
    camera_password,
    chrome,
    folder_list,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Field classification
# ---------------------------------------------------------------------------

# Field names that always get redacted (write-only). The form posts back the
# previous value if the user leaves it blank, so they don't get clobbered to
# empty when editing a different field.
_SENSITIVE_FIELDS = frozenset(
    {
        "password",
        "client_secret",
        "anon_key",
        "service_role_key",
        "plugin_signing_key",
        "access_token",
        "refresh_token",
        "license_key",
    }
)

# Sections the app owns and the operator must not hand-edit. They are still
# loaded, saved and preserved — just never rendered as a form.
#
# [SCHEMA] records which config schema the file is written in. It is a plain
# int, so without this it would render as an editable number field: setting it
# ahead of what this build understands makes startup hard-fail by design (see
# config_migrations.pending), and setting it back re-runs migrations. Neither
# is something to offer behind a text box.
_MACHINE_OWNED_SECTIONS = frozenset({"SCHEMA"})
# Shown elsewhere: the team picker, and the dashboard's one-time notice.
#: Fields with a fixed set of values, shown as a choice instead of free text.
_VISIBILITY = (
    ("private", "Private (only your YouTube account)"),
    ("unlisted", "Unlisted (anyone with the link)"),
    ("public", "Public (anyone)"),
)
_CHOICE_FIELDS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("YOUTUBE", "privacy_status"): _VISIBILITY,
    ("YOUTUBE", "team_game_privacy"): _VISIBILITY,
}

_SEPARATE_EDITOR_FIELDS = frozenset(
    {
        ("TTT", "team_id"),
        ("YOUTUBE", "team_game_notice"),
        # Switched by the ball-tracking choice (see _render_tracking).
        ("PIPELINE", "enabled"),
        # The two folders (see _render_folders).
        ("STORAGE", "path"),
        ("ARCHIVE", "path"),
        ("ARCHIVE", "after_upload"),
    }
)


@dataclass(frozen=True)
class _PlainSection:
    """What most people change, in their words. Every other setting is under
    Advanced, by its name in config.ini."""

    alias: str
    title: str
    intro: str
    fields: tuple[tuple[str, str, str], ...]  # name, label, hint
    links: str = ""

    def names(self) -> set[tuple[str, str]]:
        return {(self.alias, name) for name, _, _ in self.fields}


_PLAIN = (
    _PlainSection(
        "YOUTUBE",
        "Uploads and YouTube",
        "Soccer-Cam puts your finished games on YouTube.",
        (
            ("enabled", "Upload games", ""),
            (
                "team_game_privacy",
                "Who can see team games",
                "Games from your Team Tech Tools schedule.",
            ),
            ("privacy_status", "Who can see other videos", ""),
        ),
        '<a class="btn btn-secondary" href="/#youtube">YouTube account</a>',
    ),
    _PlainSection(
        "TTT",
        "Team Tech Tools",
        "Soccer-Cam finds the right game on your team's schedule and adds the video "
        "to it.",
        (("enabled", "Use Team Tech Tools", ""),),
        '<a class="btn btn-secondary" href="/setup/ttt/team">Recording team</a>'
        '<a class="btn btn-secondary" href="/#auth">Account</a>',
    ),
    _PlainSection(
        "NTFY",
        "Notifications",
        "Soccer-Cam sends game updates and questions to your phone through the free "
        "ntfy app.",
        (
            ("enabled", "Send to my phone", ""),
            (
                "topic",
                "Topic",
                "Pick a name that's hard to guess, and subscribe to it in the ntfy app.",
            ),
            (
                "unplug_notification",
                "Say when the camera is done",
                "Tells you when downloads finish, so you can unplug it.",
            ),
        ),
    ),
)


def _is_union(annotation: Any) -> bool:
    """Whether ``annotation`` is a union: ``Optional[X]`` (``typing.Union``) or
    ``X | None`` (``types.UnionType``). Every optional field in config.py is
    written ``X | None``, whose origin is not ``typing.Union``: checking only
    that left all of them, update_api_url among them, off the form."""
    return typing.get_origin(annotation) in (typing.Union, types.UnionType)


def _is_scalar_field(annotation: Any) -> bool:
    """Return True for scalar types (incl. Optional[scalar] and scalar | None)."""
    origin = typing.get_origin(annotation)
    if origin is None:
        return annotation in (str, int, float, bool, type(None))
    if _is_union(annotation):
        return all(_is_scalar_field(a) for a in typing.get_args(annotation))
    return False


def _input_type_for(annotation: Any, name: str) -> str:
    """HTML <input type=...> attr for a Python field."""
    args = typing.get_args(annotation)
    base = annotation
    if _is_union(annotation):
        base = next((a for a in args if a is not type(None)), str)

    if name in _SENSITIVE_FIELDS:
        return "password"
    if base is bool:
        return "checkbox"
    if base in (int, float):
        return "number"
    return "text"


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

_PAGE = """\
<!DOCTYPE html>
<html lang="en">
<head>
__CHROME_HEAD__
<style>
/* Page-specific: the dense settings grid, the on/off control and the sticky
   save bar. Everything else -- topbar, rail, buttons, inputs, panels, banners
   -- comes from static/soccer-cam.css. Do not restyle shared classes here. */

.headline {
  font-family: var(--font-headline);
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  font-size: clamp(32px, 5vw, 48px);
  line-height: 0.92;
  margin: 0 0 8px;
}
.lede { max-width: 56ch; margin: 0 0 24px; }


section.cfg {
  margin: 32px 0 0;
  padding-top: 24px;
  border-top: 1px solid var(--color-border);
  scroll-margin-top: 88px;
}

.sec-head { display: flex; align-items: baseline; gap: 16px; margin-bottom: 20px; }
.sec-title {
  font-family: var(--font-headline);
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 24px;
  line-height: 1;
  margin: 0;
}

/* One settings row: label left, control right. */
.cfg-field {
  display: grid;
  grid-template-columns: minmax(160px, 200px) 1fr;
  gap: 24px;
  align-items: start;
  padding: 12px 0;
  border-bottom: 1px solid var(--color-border-light);
}
.cfg-field:last-child { border-bottom: none; }
.cfg-field-label {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--color-text-secondary);
  padding-top: 10px;
}
/* The sections in plain words. */
.cfg-intro { margin: 0 0 12px; color: var(--color-text-secondary); font-size: 14px; }
.cfg--plain .cfg-field-label {
  font-family: var(--font-body);
  font-size: 14px;
  text-transform: none;
  letter-spacing: normal;
  color: var(--color-text-primary);
}
.cfg--plain .btn-row { margin: 16px 0 0; }
.advanced { margin-top: 48px; }
.cfg-field-control { min-width: 0; }
.cfg-field-control input {
  max-width: 460px;
  font-family: var(--font-mono);
  font-size: 13px;
}
.cfg-field-control input::placeholder {
  color: var(--color-text-muted);
  font-style: italic;
}

section.cfg:has(#finished-games option[value="keep"]:checked) .finished-folder { display: none; }

/* On/off control. The :has() selectors keep the highlight in sync with the
   checkbox on click; without them the state would look frozen until save. */
.toggle {
  display: inline-flex;
  align-items: center;
  border: 1px solid var(--color-border);
  border-radius: var(--radius-sm);
  background: var(--color-bg-input);
  cursor: pointer;
  user-select: none;
  width: max-content;
  overflow: hidden;
}
.toggle input { display: none; }
.toggle .pip {
  font-family: var(--font-mono);
  font-size: 10px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  padding: 7px 14px;
  color: var(--color-text-muted);
  transition:
    color var(--transition-fast),
    background-color var(--transition-fast);
}
.toggle:has(input:checked) .pip-on {
  background: var(--color-accent);
  color: var(--color-text-inverse);
}
.toggle:has(input:not(:checked)) .pip-off {
  background: var(--color-bg-hover);
  color: var(--color-text-primary);
}
.toggle:focus-within { outline: 2px solid var(--color-accent); outline-offset: 2px; }

/* A section whose `enabled` toggle is off hides the rest of its controls --
   there is nothing to decide until it is switched on. Driven by :has(), the
   same mechanism the toggle already uses for its own highlight, so it
   responds to the click rather than waiting for a save-and-reload.

   Hidden, not removed: display:none inputs still post, so switching a
   section off does not quietly discard what was configured in it. */
.cfg-off-note {
  display: none;
  margin: 0 0 12px;
  font-size: 12px;
  color: var(--color-text-muted);
}
section.cfg:has(.cfg-field--gate input[type="checkbox"]:not(:checked)) .cfg-gated {
  display: none;
}
section.cfg:has(.cfg-field--gate input[type="checkbox"]:not(:checked))
  .cfg-off-note {
  display: block;
}

/* Sticky save bar. */
.savebar {
  position: sticky;
  bottom: 0;
  margin: 48px -28px -80px;
  padding: 18px 28px;
  background: linear-gradient(180deg, transparent 0, var(--color-bg-primary) 32%);
  display: flex;
  align-items: center;
  gap: 16px;
  border-top: 1px solid var(--color-border);
  z-index: var(--z-base);
}

@media (max-width: 900px) {
  .cfg-field { grid-template-columns: 1fr; gap: 6px; }
  .cfg-field-label { padding-top: 0; }
  /* Stack the bar: side by side, the hint squeezed "Save changes" onto two
     lines and shrank the tap target. */
  .savebar {
    margin: 32px -16px 0;
    padding: 16px;
    flex-direction: column;
    align-items: stretch;
    gap: 8px;
  }
  .savebar .btn { width: 100%; }
}
</style>
</head>
<body>
__CHROME_TOPBAR__
<main class="shell shell--rail">
  <aside class="rail">
    <h2>Sections</h2>
    <ol>__RAIL__</ol>
  </aside>
  <div>
    <h1 class="headline">Settings</h1>
    __FLASH__
    <form method="post" action="/config">
      __SECTIONS__
      <details class="advanced" id="advanced"__OPEN__>
        <summary>Advanced</summary>
        <p class="muted">Settings you rarely need, by their names in config.ini. Saved passwords and keys appear blank; leave them blank to keep what's saved.</p>
        __ADVANCED__
      </details>
      <div class="savebar">
        <button type="submit" class="btn">Save changes</button>
        <span class="hint">Soccer-Cam will use your new settings as soon as it isn't busy with a game.</span>
      </div>
    </form>
  </main>
</div>
<script>
// Highlight the rail entry for whichever section is closest to the viewport top.
(function () {
  const links = document.querySelectorAll('.rail a[data-anchor]');
  const sections = Array.from(links, (a) => document.getElementById(a.dataset.anchor));
  if (!links.length || !sections.length) return;
  const setActive = (id) => {
    links.forEach((a) => a.classList.toggle('active', a.dataset.anchor === id));
  };
  setActive(sections[0].id);
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => { if (e.isIntersecting) setActive(e.target.id); });
    },
    { rootMargin: '-40% 0px -55% 0px' }
  );
  sections.forEach((s) => io.observe(s));
  // Smooth-scroll on anchor click
  links.forEach((a) => a.addEventListener('click', (ev) => {
    const id = a.dataset.anchor;
    const el = document.getElementById(id);
    if (!el) return;
    ev.preventDefault();
    if (el.tagName === 'DETAILS') el.open = true;
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    history.replaceState(null, '', '#' + id);
  }));
})();
</script>
<script>__KEEP_OPEN_JS__</script>
__FOLDER_JS__
</body>
</html>
"""


def _section_anchor(alias: str) -> str:
    """DOM id for a section — used by both the rail nav and scroll target."""
    return "sec-" + alias.lower().replace(".", "-").replace("_", "-")


def _render_field(
    section_alias: str,
    field_name: str,
    field_info,
    value: Any,
    label: str = "",
    hint: str = "",
) -> str:
    """One setting, called *label*, or by its name in config.ini."""
    annotation = field_info.annotation
    input_type = _input_type_for(annotation, field_name)
    name = f"{section_alias}.{field_name}"
    label = html.escape(label or field_name.replace("_", " "))
    note = f'<p class="hint">{html.escape(hint)}</p>' if hint else ""

    if input_type == "checkbox":
        is_on = bool(value)
        # `enabled` gates the rest of its section -- see _render_section.
        gate = " cfg-field--gate" if field_name == "enabled" else ""
        # Visual highlight is driven by `.toggle:has(input:checked)` in CSS,
        # so it stays accurate when the user clicks; we don't need a render-
        # time class. Hidden input ensures unchecked posts a value at all.
        return (
            f'<div class="cfg-field{gate}">'
            f'<label class="cfg-field-label" for="{name}">{label}</label>'
            f'<div class="cfg-field-control">'
            f'<label class="toggle">'
            f'<input type="hidden" name="{name}" value="false">'
            f'<input id="{name}" type="checkbox" name="{name}" value="true"'
            f"{' checked' if is_on else ''}>"
            f'<span class="pip pip-off">Off</span>'
            f'<span class="pip pip-on">On</span>'
            f"</label>{note}"
            f"</div></div>"
        )

    if field_name in _SENSITIVE_FIELDS:
        return (
            f'<div class="cfg-field">'
            f'<label class="cfg-field-label" for="{name}">{label}</label>'
            f'<div class="cfg-field-control">'
            f'<input id="{name}" type="password" name="{name}" value="" '
            f'placeholder="(unchanged)" autocomplete="new-password">'
            f"</div></div>"
        )

    choices = _CHOICE_FIELDS.get((section_alias, field_name))
    if choices:
        current = str(value or "").lower()
        if current not in {v for v, _ in choices}:
            choices = ((current, current), *choices)  # keep an unusual value
        options = "".join(
            f'<option value="{html.escape(v)}"'
            f"{' selected' if v == current else ''}>{html.escape(text)}</option>"
            for v, text in choices
        )
        return (
            f'<div class="cfg-field">'
            f'<label class="cfg-field-label" for="{name}">{label}</label>'
            f'<div class="cfg-field-control">'
            f'<select id="{name}" name="{name}">{options}</select>{note}'
            f"</div></div>"
        )

    str_val = "" if value is None else html.escape(str(value))
    # Else the browser refuses 2.5, unseen when the field is under Advanced.
    step = ' step="any"' if input_type == "number" else ""
    return (
        f'<div class="cfg-field">'
        f'<label class="cfg-field-label" for="{name}">{label}</label>'
        f'<div class="cfg-field-control">'
        f'<input id="{name}" type="{input_type}"{step} name="{name}" value="{str_val}">'
        f"{note}</div></div>"
    )


def _render_section(section_alias: str, model: BaseModel) -> str:
    """Render one config section.

    Where a section has an ``enabled`` field, that toggle is hoisted out and
    the rest of the section is wrapped in ``.cfg-gated``, which CSS collapses
    while the toggle is off. Nine sections work this way; TTT alone hides
    twenty fields that mean nothing until it is switched on.

    The gated fields stay in the DOM rather than being dropped at render time,
    for two reasons: the section shows and hides the instant the toggle moves,
    with no round trip; and ``display: none`` inputs still post, so turning a
    section off never silently discards what was configured in it.
    """
    if section_alias in _MACHINE_OWNED_SECTIONS:
        return ""
    plain = {name for section in _PLAIN for name in section.names()}
    gate = ""
    rows: list[str] = []
    for field_name, field_info in type(model).model_fields.items():
        if (section_alias, field_name) in _SEPARATE_EDITOR_FIELDS | plain:
            continue  # shown further up, in plain words
        if not _is_scalar_field(field_info.annotation):
            continue  # Lists / dicts / nested models out of scope for v1
        value = getattr(model, field_name)
        rendered = _render_field(section_alias, field_name, field_info, value)
        if field_name == "enabled":
            gate = rendered
        else:
            rows.append(rendered)
    if not gate and not rows:
        return ""

    anchor = _section_anchor(section_alias)
    if any(alias == section_alias for alias, _ in plain):
        anchor += "-more"  # the plain section has the short one
    return _section(anchor, section_alias, gate, rows)


def _section(
    anchor: str, title: str, gate: str, rows: list[str], intro: str = "", end: str = ""
) -> str:
    body = "\n".join(rows)
    if gate and rows:
        body = (
            f"{gate}"
            f'<p class="cfg-off-note">Turn this on to see more settings.</p>'
            f'<div class="cfg-gated">{body}</div>'
        )
    elif gate:
        # Only the toggle is editable here -- the section's other fields are
        # lists or dicts, which this editor does not render. Nothing to gate,
        # so do not promise settings that are not there.
        body = gate
    plain = " cfg--plain" if intro else ""
    lead = f'<p class="cfg-intro">{html.escape(intro)}</p>' if intro else ""
    return (
        f'<section class="cfg{plain}" id="{anchor}">'
        f'<header class="sec-head">'
        f'<h2 class="sec-title">{html.escape(title)}</h2>'
        f"</header>{lead}{body}{end}</section>"
    )


def _render_plain(section: _PlainSection, config: Config) -> str:
    model = next(
        getattr(config, name)
        for name, info in Config.model_fields.items()
        if info.alias == section.alias
    )
    fields = type(model).model_fields
    rows = [
        _render_field(section.alias, name, fields[name], getattr(model, name), *words)
        for name, *words in section.fields
    ]
    gate, *rest = rows  # each starts with "enabled"
    return _section(
        _section_anchor(section.alias),
        section.title,
        gate,
        rest,
        section.intro,
        f'<p class="btn-row">{section.links}</p>' if section.links else "",
    )


def _render_cameras(config: Config) -> str:
    """A camera is added in setup's camera step, changed on its own page
    (camera_edit.py), and turned on and off on Status. This says where."""
    names = "".join(
        f"<li>{html.escape(camera_names.shown(c.name))}"
        f"{'' if c.enabled else ' (turned off)'}</li>"
        for c in config.cameras
    )
    several = len(config.cameras) > 1
    change = "".join(
        f'<a class="btn btn-secondary" href="/config/camera?name={quote(c.name)}">'
        "Camera settings"
        f"{f' ({html.escape(camera_names.shown(c.name))})' if several else ''}</a>"
        for c in config.cameras
    )
    return _section(
        "sec-camera",
        "Camera",
        "",
        [f"<ul>{names}</ul>" if names else "<p>No camera yet.</p>"],
        "Soccer-Cam downloads your games from this camera.",
        '<p class="btn-row">'
        f"{change}"
        '<a class="btn btn-secondary" href="/#cameras">Turn on or off</a>'
        '<a class="btn btn-secondary" href="/setup/camera?add=1">Add a camera</a></p>',
    )


#: What happens to a game's files after its upload. The other two values of
#: ``[ARCHIVE] after_upload`` stay selectable where config.ini has them.
_FINISHED_GAMES = (
    ("keep", "Stay in the same folder"),
    ("move", "Move to another folder"),
)


def _render_folders(config: Config, problems: dict[str, str]) -> str:
    """Where new games are saved, and where finished ones go. *problems*: by field,
    why a folder can't be used."""
    choices = _FINISHED_GAMES
    current = config.archive.after_upload
    if current not in {value for value, _ in choices}:
        choices = (*choices, (current, current))
    options = "".join(
        f'<option value="{value}"{" selected" if value == current else ""}>'
        f"{html.escape(text)}</option>"
        for value, text in choices
    )
    return (
        '<section class="cfg cfg--plain" id="sec-video-folders">'
        '<header class="sec-head"><h2 class="sec-title">Video folders</h2></header>'
        '<p class="cfg-intro">Where your games are saved.</p>'
        '<div class="cfg-field">'
        '<label class="cfg-field-label" for="STORAGE.path">New games</label>'
        '<div class="cfg-field-control">'
        + folder_list.field(
            "STORAGE.path",
            "Folder for new games",
            config.storage.path,
            problems.get("STORAGE.path", ""),
        )
        + '<p class="hint">Only new games are saved here. Videos you already have '
        "stay where they are.</p></div></div>"
        '<div class="cfg-field">'
        '<label class="cfg-field-label" for="finished-games">Finished games</label>'
        '<div class="cfg-field-control">'
        f'<select id="finished-games" name="ARCHIVE.after_upload">{options}</select>'
        '<div class="finished-folder" style="margin-top:8px">'
        + folder_list.field(
            "ARCHIVE.path",
            "Folder for finished games",
            config.archive.path,
            problems.get("ARCHIVE.path", ""),
        )
        + '<p class="hint">After a game finishes uploading, its videos move to this folder.</p>'
        "</div></div></div></section>"
    )


def _render_tracking(config: Config) -> str:
    """The ball-tracking choice setup asked about, as one setting."""
    current = tracking_choice.current_choice(config.pipeline)
    choices = [(value, name) for value, name, _ in tracking_choice.CHOICES]
    if current == tracking_choice.CUSTOM:
        choices.append((current, "Your own processing steps"))
    options = "".join(
        f'<option value="{value}"{" selected" if value == current else ""}>'
        f"{html.escape(name)}</option>"
        for value, name in choices
    )
    meanings = "".join(
        f'<p class="hint">{html.escape(name)}: {html.escape(meaning)}</p>'
        for _, name, meaning in tracking_choice.CHOICES
    )
    warning = ""
    if current == tracking_choice.AUTOCAM:
        problem = tracking_choice.autocam_problem(
            tracking_choice.configured_autocam(config)
        )
        if problem:
            warning = f'<p class="warn">{html.escape(problem)}</p>'
    return (
        '<section class="cfg cfg--plain" id="sec-tracking">'
        '<header class="sec-head"><h2 class="sec-title">Ball tracking</h2></header>'
        '<p class="cfg-intro">The video follows the ball, like a camera operator would.</p>'
        '<div class="cfg-field">'
        '<label class="cfg-field-label" for="tracking">Follow the ball with</label>'
        '<div class="cfg-field-control">'
        f'<select id="tracking" name="tracking">{options}</select>'
        f"{meanings}{warning}"
        '<p class="hint">After choosing AutoCam, sign out of Windows and sign back in once. '
        "If Soccer-Cam can&rsquo;t find it, enter its location under "
        '<a href="#sec-autocam">Advanced</a>.</p>'
        "</div></div></section>"
    )


def _apply_tracking(current: Config, new: Config, choice: str | None) -> str:
    """Apply the ball-tracking choice to ``new``; returns why it cannot be."""
    if choice is None:
        return ""  # a form without the field changes nothing
    if choice not in (
        *(value for value, _, _ in tracking_choice.CHOICES),
        tracking_choice.CUSTOM,
    ):
        return "Ball tracking: choose one of the options."
    changed = choice != tracking_choice.current_choice(current.pipeline)
    if choice == tracking_choice.AUTOCAM:
        path = (new.autocam.executable or "").strip()
        if path == (current.autocam.executable or "").strip():
            path = ""  # not edited: the step keeps the path it has
        if changed:
            path = (
                path
                or tracking_choice.configured_autocam(new)
                or tracking_choice.find_autocam()
            )
            problem = tracking_choice.autocam_problem(path)
            if problem:
                return f"Ball tracking: {problem}"
        tracking_choice.set_choice(new, choice, autocam_path=path)
    elif changed:
        tracking_choice.set_choice(new, choice)
    return ""


def _render_page(
    config: Config,
    flash: str = "",
    onboarding_complete: bool = True,
    problems: dict[str, str] | None = None,
    advanced_open: bool = False,
) -> str:
    plain = [
        ("sec-video-folders", "Video folders", _render_folders(config, problems or {})),
        ("sec-tracking", "Ball tracking", _render_tracking(config)),
        ("sec-camera", "Camera", _render_cameras(config)),
        *(
            (_section_anchor(s.alias), s.title, _render_plain(s, config))
            for s in _PLAIN
        ),
    ]
    advanced = [
        _render_section(info.alias or name.upper(), getattr(config, name))
        for name, info in Config.model_fields.items()
        if isinstance(getattr(config, name), BaseModel)  # not the list of cameras
    ]
    rail = "\n".join(
        f'<li><a data-anchor="{anchor}" href="#{anchor}">{title}</a></li>'
        for anchor, title in (
            *((anchor, title) for anchor, title, _ in plain),
            ("advanced", "Advanced"),
        )
    )
    return (
        _PAGE.replace("__CHROME_HEAD__", chrome.head("Settings"))
        .replace(
            "__CHROME_TOPBAR__",
            chrome.tally()
            + chrome.topbar("/config", onboarding_complete=onboarding_complete),
        )
        .replace("__FLASH__", flash)
        .replace("__FOLDER_JS__", folder_list.JS)
        .replace("__KEEP_OPEN_JS__", chrome.KEEP_OPEN_JS)
        .replace("__OPEN__", " open" if advanced_open else "")
        .replace("__SECTIONS__", "\n".join(shown for _, _, shown in plain))
        .replace("__ADVANCED__", "\n".join(advanced))
        .replace("__RAIL__", rail)
    )


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------


def _coerce(annotation: Any, raw: str | None) -> Any:
    """Convert a form-string back to the field's expected type."""
    args = typing.get_args(annotation)
    base = annotation
    nullable = False
    if _is_union(annotation):
        nullable = type(None) in args
        base = next((a for a in args if a is not type(None)), str)

    if raw is None:
        return None if nullable else ""
    if base is bool:
        return raw.lower() in ("true", "1", "yes", "on")
    # Pass numeric strings through unchanged when they don't parse — Pydantic
    # validation will produce a clear field-level error in the UI.
    if base is int:
        if raw == "":
            return None if nullable else 0
        try:
            return int(raw)
        except ValueError:
            return raw
    if base is float:
        if raw == "":
            return None if nullable else 0.0
        try:
            return float(raw)
        except ValueError:
            return raw
    if raw == "" and nullable:
        return None  # left empty: unset, so the key stays out of config.ini
    return raw  # str


def _apply_form(current: Config, form_data: dict[str, str]) -> tuple[Config, list[str]]:
    """Build a new Config from the current state + form overrides.

    Returns (new_config, errors). errors is a list of human-readable
    strings on validation failure.
    """
    # Start from the current model, layer the form values on top per section.
    overrides: dict[str, dict[str, Any]] = {}
    for key, raw in form_data.items():
        if "." not in key:
            continue
        section, field_name = key.split(".", 1)
        overrides.setdefault(section, {})[field_name] = raw

    # Merge with the current config (so unedited sections + non-scalar
    # fields stay intact).
    payload: dict[str, Any] = {}
    for cfg_field, info in Config.model_fields.items():
        section_value = getattr(current, cfg_field)
        alias = info.alias or cfg_field.upper()
        if not isinstance(section_value, BaseModel):
            payload[cfg_field] = section_value
            continue
        merged = section_value.model_dump()
        section_overrides = overrides.get(alias, {})
        for fn, finfo in type(section_value).model_fields.items():
            if (alias, fn) in _SEPARATE_EDITOR_FIELDS or not _is_scalar_field(
                finfo.annotation
            ):
                continue
            if fn in section_overrides:
                raw = section_overrides[fn]
                # Sensitive fields: blank means "keep existing"
                if fn in _SENSITIVE_FIELDS and raw == "":
                    continue
                merged[fn] = _coerce(finfo.annotation, raw)
        payload[alias] = merged
    payload["cameras"] = [c.model_dump() for c in current.cameras]

    try:
        new_config = Config.model_validate(payload, by_alias=True, by_name=True)
        return new_config, []
    except ValidationError as exc:
        errors = [
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        ]
        return current, errors


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


def _apply_folders(
    current: Config, new: Config, form_data: dict[str, str]
) -> dict[str, str]:
    """Put the folders chosen into ``new``, made where they are new. Returns, by
    field, why one can't be used. A folder that wasn't changed isn't checked."""
    problems = {}

    def chosen(name: str, was: str) -> str:
        text = form_data.get(name, "").strip()
        if not text or text == was:
            return was
        folder, problem = video_folder.prepare(text, was)
        if problem:
            problems[name] = problem
        return folder

    new.storage.path = chosen("STORAGE.path", current.storage.path)
    after = form_data.get("ARCHIVE.after_upload")
    if after in ("keep", "copy", "move", "discard"):
        new.archive.after_upload = after
    if new.archive.after_upload in ("copy", "move"):
        new.archive.path = chosen("ARCHIVE.path", current.archive.path)
        if not new.archive.path and not any(t.archive_path for t in new.teams.values()):
            problems["ARCHIVE.path"] = "Choose a folder for finished games."
    return problems


def build_router(config_path: Path) -> APIRouter:
    """Build the FastAPI router for the config editor.

    The host-allowlist + Origin/Referer middleware on the parent app
    already handles the CSRF-side defenses; this router just renders
    the form and persists on POST.
    """
    router = APIRouter()

    def _done() -> bool:
        """Whether setup has been finished, for the nav's benefit.

        Settings is reachable during onboarding, and while onboarding is
        unfinished ``/`` redirects to the wizard -- so the nav must not offer
        Status from here either.
        """
        try:
            return not config_needs_onboarding(config_path)
        except Exception:  # a nav decision must never break the page
            return True

    @router.get("/config", response_class=HTMLResponse)
    def get_config(
        request: Request, saved: int = 0, sound: str = "", ttt_password: str = ""
    ) -> HTMLResponse:
        config = load_config(config_path)
        if config is None:
            raise HTTPException(
                status_code=500,
                detail=f"Could not load config from {config_path}",
            )
        flash = ""
        if saved:
            flash = '<div class="banner banner--ok">Saved. Soccer-Cam will use your new settings as soon as it isn&rsquo;t busy with a game.</div>'
        if sound in camera_edit.SOUND_SAID:
            flash += (
                '<div class="banner banner--warn">'
                f"{html.escape(camera_edit.SOUND_SAID[sound])}</div>"
            )
        if ttt_password in camera_password.SAID:
            kind = "warn" if ttt_password == "failed" else "ok"
            flash += (
                f'<div class="banner banner--{kind}">'
                f"{html.escape(camera_password.SAID[ttt_password])}</div>"
            )
        return HTMLResponse(
            _render_page(config, flash=flash, onboarding_complete=_done())
        )

    @router.post("/config", response_class=HTMLResponse)
    async def post_config(request: Request) -> HTMLResponse:
        form = await request.form()
        form_data = {k: v for k, v in form.items() if isinstance(v, str)}
        config = load_config(config_path)
        if config is None:
            raise HTTPException(
                status_code=500,
                detail=f"Could not load config from {config_path}",
            )
        new_config, errors = _apply_form(config, form_data)
        if not errors:
            problem = _apply_tracking(config, new_config, form_data.get("tracking"))
            errors = [problem] if problem else []
        if errors:
            err_items = "".join(f"<li>{html.escape(e)}</li>" for e in errors)
            flash = (
                '<div class="banner banner--bad"><strong>Not saved. Please check:</strong>'
                f"<ul>{err_items}</ul></div>"
            )
            return HTMLResponse(
                _render_page(
                    config, flash=flash, onboarding_complete=_done(), advanced_open=True
                ),
                status_code=422,
            )

        problems = _apply_folders(config, new_config, form_data)
        if problems:
            return HTMLResponse(
                _render_page(
                    new_config, onboarding_complete=_done(), problems=problems
                ),
                status_code=422,
            )

        try:
            save_config(new_config, config_path)
        except OSError as exc:
            logger.error("CONFIG_EDITOR: save failed: %s", exc)
            flash = (
                '<div class="banner banner--bad"><strong>Could not save</strong>Could not write to '
                f"<code>{html.escape(str(config_path))}</code>: {html.escape(str(exc))}</div>"
            )
            return HTMLResponse(
                _render_page(new_config, flash=flash, onboarding_complete=_done()),
                status_code=500,
            )

        return RedirectResponse(url="/config?saved=1", status_code=303)

    return router
