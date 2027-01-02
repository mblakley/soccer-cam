"""The "Process this game" form: who played in a recording that is waiting for its
game details and, if known, when the game kicked off."""

import html
import json
import os
import re
from datetime import datetime, time, timedelta
from pathlib import Path

from video_grouper.models import DirectoryState, MatchInfo
from video_grouper.models.match_info import TEST_MATCH_DETAILS
from video_grouper.utils.paths import get_combined_video_path, get_match_info_path
from video_grouper.utils.recording_timeline import camera_spans
from video_grouper.web import field_page, games_picker

GROUP_NAME = re.compile(r"\d{4}\.\d{2}\.\d{2}-\d{2}\.\d{2}\.\d{2}")

#: Seconds kept before the kickoff.
BEFORE_KICKOFF = 60

Span = games_picker.Span


def group_start(name: str) -> datetime:
    return datetime.strptime(name, "%Y.%m.%d-%H.%M.%S")


def recorded_spans(
    group: Path, storage: Path, duration: float | None = None
) -> list[Span]:
    """When the joined video was filmed, in the camera's local time. *duration* is
    its length, for a recording whose file times are gone."""
    files = [
        f
        for f in DirectoryState(str(group), str(storage)).files.values()
        if f.start_time and not f.skip and f.status != "skipped"
    ]
    spans: list[Span] = []
    for span in camera_spans(get_combined_video_path(str(group), str(storage)), files):
        start = datetime.fromisoformat(span["file_start"]).replace(tzinfo=None)
        start += timedelta(seconds=span["source_offset"])
        end = start + timedelta(seconds=span["duration"])
        spans.append((start, end, span["video_start"]))
    if spans:
        return spans
    position = 0.0
    for f in sorted(files, key=lambda f: f.start_time):
        start = f.start_time.replace(tzinfo=None)
        end = (f.end_time or f.start_time).replace(tzinfo=None)
        spans.append((start, end, position))
        position += (end - start).total_seconds()
    if not spans and duration:
        start = group_start(group.name)
        spans.append((start, start + timedelta(seconds=duration), 0.0))
    return spans


def start_offset(spans: list[Span], kickoff: time) -> str | None:
    """Where to start the game in the joined video, a minute before *kickoff*; None
    when that time isn't in the recording."""
    if not spans:
        return None
    first, last = spans[0][0], spans[-1][1]
    day = first.date()
    while day <= last.date():
        moment = datetime.combine(day, kickoff)
        # A typed time stands for its whole minute.
        if moment + timedelta(seconds=59) >= first and moment <= last:
            break
        day += timedelta(days=1)
    else:
        return None
    position = 0.0
    for start, end, video_start in spans:
        if moment <= end:
            position = video_start + max(0.0, (moment - start).total_seconds())
            break
    seconds = max(0, int(position) - BEFORE_KICKOFF)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _known(value: str) -> str:
    value = value.strip()
    return "" if value.lower() == "unknown" else value


def known_details(group: Path, storage: Path) -> dict[str, str]:
    """What the form starts with: the schedule's details, and the team of the
    latest game before."""
    path = get_match_info_path(str(group), str(storage))
    info = MatchInfo.from_file(path) if os.path.isfile(path) else None
    known = {
        "my_team": _known(info.my_team_name) if info else "",
        "opponent": _known(info.opponent_team_name) if info else "",
        "location": _known(info.location) if info else "",
        "kickoff": "",
    }
    if not known["my_team"]:
        known["my_team"] = _last_team(group, storage)
    return known


def _last_team(group: Path, storage: Path) -> str:
    others = sorted(
        (d for d in storage.iterdir() if GROUP_NAME.fullmatch(d.name) and d != group),
        reverse=True,
    )
    for other in others:
        path = other / "match_info.ini"
        info = MatchInfo.from_file(str(path)) if path.is_file() else None
        team = _known(info.my_team_name) if info else ""
        if team and team != TEST_MATCH_DETAILS["my_team_name"]:
            return team
    return ""


def is_waiting(group: Path, storage: Path) -> bool:
    """Joined, but not going on: its game details are missing."""
    try:
        state = json.loads((group / "state.json").read_text("utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(state, dict) or state.get("status") != "combined":
        return False
    path = get_match_info_path(str(group), str(storage))
    info = MatchInfo.from_file(path) if os.path.isfile(path) else None
    return not (info and info.is_populated())


def waiting_games(storage: Path) -> list[str]:
    if not storage.is_dir():
        return []
    return sorted(
        d.name
        for d in storage.iterdir()
        if GROUP_NAME.fullmatch(d.name) and is_waiting(d, storage)
    )


def recorded(spans: list[Span], name: str) -> str:
    start = spans[0][0] if spans else group_start(name)
    text = f"{start:%A} {start.day} {start:%B %Y}, {start:%H:%M}"
    return f"{text}&ndash;{spans[-1][1]:%H:%M}" if spans else text


def render_form(
    name: str,
    spans: list[Span],
    values: dict[str, str],
    error: str = "",
    *,
    ask_size: bool = False,
) -> str:
    location = values["location"] or "Home"
    places = ["Home", "Away"]
    chosen = next((p for p in places if p.lower() == location.lower()), location)
    if chosen not in places:
        places.append(chosen)
    where = "".join(
        f'<label><input type="radio" name="location" value="{html.escape(place)}"'
        f"{' checked' if place == chosen else ''}> {html.escape(place)}</label>"
        for place in places
    )

    def box(field: str, label: str, kind: str, extra: str) -> str:
        return (
            f'<div><label class="field-label" for="{field}">{label}</label>'
            f'<input id="{field}" name="{field}" type="{kind}" {extra} '
            f'value="{html.escape(values[field])}"></div>'
        )

    named = 'required maxlength="100" autocomplete="off"'
    size = (
        f"{field_page.size_fields(values)}"
        '<p class="hint">You can leave this blank. Soccer-Cam will use the size you '
        "saved for this team at this place, or assume a full-size field. You can add or "
        "change it later.</p>"
        if ask_size
        else ""
    )
    problem = f'<p class="err" role="alert">{html.escape(error)}</p>' if error else ""
    return (
        f"<p>Recorded {recorded(spans, name)}.</p>{problem}"
        f'<form method="post" action="/recordings/{name}/details" class="col">'
        f"{box('my_team', 'Your team', 'text', named)}"
        f"<div data-one>{box('opponent', 'Opponent', 'text', named)}</div>"
        '<fieldset class="row"><legend class="field-label">Home or away?</legend>'
        f"{where}</fieldset>"
        f"<div data-one>{box('kickoff', 'Kickoff time (optional)', 'time', '')}"
        '<p class="hint">The video starts one minute before kickoff. Leave it empty '
        "to process the whole recording.</p></div>"
        f"{games_picker.render(name, spans, values.get('games', ''))}"
        f"{size}"
        '<div class="row"><button class="btn" type="submit">Process this game</button>'
        '<a class="btn btn-ghost" href="/#games">Back to Status</a></div></form>'
    )
