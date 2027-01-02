"""The top of the Status page: is the camera connected, was the last game uploaded,
does anything need me? Each answer says what to do when it isn't a yes."""

import html
from dataclasses import dataclass
from datetime import datetime

from video_grouper.web import camera_names

# A game in one of these states goes on by itself.
_UPLOADED = {"complete", "archived"}
_READY = {"pipeline_complete", "ball_tracking_complete"}
_FAILED = {"download_failed", "pipeline_failed", "upload_blocked"}
_NO_GAME = {"skipped", "not_a_game"}
# Its video is no longer here to process.
_GONE = _NO_GAME | {"archived"}


@dataclass(frozen=True)
class Need:
    """One thing only the person can do."""

    text: str
    href: str
    label: str


@dataclass(frozen=True)
class Answer:
    question: str
    tone: str  # a status dot: on, off, warn or bad
    short: str
    more: str
    href: str = ""
    label: str = ""


def when(name: str) -> str:
    """ "Saturday, August 22, 9:30 AM" for the folder "2026.08.22-09.30.00"."""
    try:
        start = datetime.strptime(name, "%Y.%m.%d-%H.%M.%S")
    except ValueError:
        return name
    return f"{start:%A}, {start:%B} {start.day}, {start.hour % 12 or 12}:{start:%M %p}"


def camera(cameras: list[dict]) -> Answer:
    """*cameras*: name, enabled, and connected (None when not known yet)."""
    question = "Is the camera connected?"
    if not cameras:
        return Answer(
            question,
            "warn",
            "No camera yet",
            "Add your camera so Soccer-Cam can download your games.",
            "/setup/camera?add=1",
            "Add a camera",
        )
    used = [c for c in cameras if c.get("enabled", True) is not False]
    if not used:
        return Answer(
            question,
            "off",
            "Turned off",
            "Soccer-Cam won't download games until you turn the camera on.",
            "#cameras",
            "Turn it on",
        )
    away = [c for c in used if c.get("connected") is False]
    if away:
        names = " and ".join(camera_names.shown(str(c.get("name"))) for c in away)
        which = names if len(used) > 1 else "the camera"
        return Answer(
            question,
            "off",
            "No",
            f"That's normal while {which} is unplugged. To download games, plug it in "
            "and connect it to your home network.",
        )
    if any(c.get("connected") is None for c in used):
        return Answer(question, "off", "Checking", "This takes a minute.")
    return Answer(question, "on", "Yes", "New games download by themselves.")


def last_game(
    games: list[dict],
    uploads_on: bool,
    waiting: dict[str, Need],
    youtube_problem: bool = False,
) -> Answer:
    """*games*: newest first. *waiting*: by name, those that need the person."""
    question = "Was the last game uploaded?"
    game = next((g for g in games if g["status"] not in _NO_GAME), None)
    if game is None:
        return Answer(
            question,
            "off",
            "No games yet",
            "Record a game, then connect the camera to your home network.",
        )
    day, status = when(game["name"]), str(game["status"])
    if status in _UPLOADED:
        return Answer(question, "on", "Yes", f"{day}: it's on YouTube.")
    if game["name"] in waiting:
        need = waiting[game["name"]]
        return Answer(
            question, "warn", "Not yet", f"{day}: {need.text}", need.href, need.label
        )
    if status in _FAILED:
        return Answer(
            question,
            "bad",
            "No",
            f"{day}: something went wrong.",
            "#games",
            "See what happened",
        )
    if status == "pipeline_cancelled":
        return Answer(
            question, "off", "No", f"{day}: you stopped it.", "#games", "Show the game"
        )
    if status in _READY and not uploads_on:
        return Answer(
            question,
            "off",
            "No, uploads are off",
            f"{day}: the video is ready on this computer.",
            "/config#sec-youtube",
            "Turn on uploads",
        )
    if status in _READY and youtube_problem:
        return Answer(
            question,
            "warn",
            "Not yet",
            f"{day}: YouTube needs your attention first.",
            "#youtube",
            "Show it",
        )
    return Answer(
        question, "off", "Not yet", f"{day}: Soccer-Cam is still working on it."
    )


def needs_me(needs: list[Need]) -> Answer:
    question = "Does anything need me?"
    if not needs:
        return Answer(question, "on", "No", "You're all set.")
    return Answer(question, "warn", "Yes", "")


def render(answers: list[Answer], needs: list[Need]) -> str:
    cards = ""
    for a in answers:
        action = (
            f'<p><a class="btn btn-sm" href="{html.escape(a.href)}">{html.escape(a.label)}</a></p>'
            if a.href
            else ""
        )
        more = f"<p>{html.escape(a.more)}</p>" if a.more else ""
        if a.question == needs_me(needs).question and needs:
            more = "<ul>" + "".join(_need(n) for n in needs) + "</ul>"
        cards += (
            f'<section class="panel glance"><h2>{html.escape(a.question)}</h2>'
            f'<p class="glance-answer"><span class="status-dot {a.tone}"></span>'
            f"{html.escape(a.short)}</p>{more}{action}</section>"
        )
    return f'<div class="glances" id="overview">{cards}</div>'


def _need(need: Need) -> str:
    return (
        f"<li>{html.escape(need.text)} "
        f'<a href="{html.escape(need.href)}">{html.escape(need.label)}</a></li>'
    )


def label(game: dict, labels: dict[str, str]) -> str:
    """The game's status in words. A joined recording whose details are known waits
    for nobody: it is being cut to the game."""
    status = str(game["status"])
    if game.get("needs_field_size"):
        return "Waiting for the field size"
    cutting = status == "combined" and game.get("match_info_populated")
    if game.get("running") or cutting:
        return "Working on it"
    return labels.get(status, status)


def games_list(
    games: list[dict], labels: dict[str, str], waiting: dict[str, Need]
) -> str:
    """The games in words. Everything else that can be done with one is under
    Advanced."""
    if not games:
        return '<p class="muted">No games yet.</p>'
    rows = ""
    for g in games[:10]:
        status = str(g["status"])
        need = waiting.get(g["name"])
        action = ""
        if need:
            action = f'<a class="btn btn-sm" href="{html.escape(need.href)}">{html.escape(need.label)}</a>'
        elif g.get("outline") == "draw" and status == "pipeline_failed":
            action = (
                '<span class="hint">Soccer-Cam didn&rsquo;t find the field.</span>'
                f'<a class="btn btn-sm" href="/recordings/{html.escape(g["name"])}/outline">'
                "Show it the field</a>"
            )
        elif g.get("without_field_size") and status not in _GONE:
            action = (
                '<span class="hint">Made as a full-size field.</span>'
                f'<a class="btn btn-sm btn-secondary" href="/recordings/{html.escape(g["name"])}/field">'
                "Add the field size</a>"
            )
        elif status in _FAILED or status == "pipeline_cancelled":
            action = '<a class="btn btn-sm btn-secondary" href="#game-controls">Try again</a>'
        if g.get("outline") == "check" and status not in _UPLOADED | _GONE:
            action += (
                f'<a class="btn btn-sm btn-ghost" href="/recordings/{html.escape(g["name"])}/outline">'
                "Check the field outline</a>"
            )
        rows += (
            f"<tr><td>{html.escape(when(g['name']))}</td>"
            f'<td><div class="btn-row">{html.escape(label(g, labels))}{action}</div></td></tr>'
        )
    return f"<table><tr><th>Game</th><th>Status</th></tr>{rows}</table>"


TAG_FILE_LINK = (
    '<p><a class="btn btn-sm btn-secondary" href="/tags">Clips from a tag file</a></p>'
)
