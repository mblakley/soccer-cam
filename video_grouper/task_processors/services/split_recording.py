"""Several games in one recording: each gets its own folder, because everything after
joining the files treats a folder as one game.

The first game stays in the recording's folder. Every other game gets a folder named
after the time it starts, with the same joined video (a hard link, which takes no
space), and waits there to be cut like any recording."""

import asyncio
import json
import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from video_grouper.integrations.recordings.base import RegisteredPart
from video_grouper.models import DirectoryState
from video_grouper.models.match_info import enter_match_info
from video_grouper.utils.atomic_json import read_json, replace_file
from video_grouper.utils.paths import get_combined_video_path
from video_grouper.utils.recording_timeline import camera_spans

logger = logging.getLogger(__name__)

MAX_GAMES = 10
MIN_SECONDS = 60

#: A cut starts at the last whole picture before the chosen moment, which can be in the
#: camera file before it.
_MARGIN = timedelta(minutes=1)

#: From when, until when, and where that starts in the joined video (seconds).
Span = tuple[datetime, datetime, float]

#: The recordings being split right now.
_busy: set[str] = set()


class SplitError(ValueError):
    """What is wrong with the games, for the person who entered them."""


class UndatedError(SplitError):
    """Nothing says when the recording was made, so times of day can't be found in it."""


@dataclass(frozen=True)
class Game:
    """One game, in whole seconds of the joined video."""

    opponent: str
    start: int
    end: int
    my_team_name: str = ""
    location: str = ""
    #: Where it is registered, once it is.
    registered: RegisteredPart | None = None


class Busy(Exception):
    """Something else is splitting this recording."""


@contextmanager
def working_on(group_dir: Path) -> Iterator[None]:
    """One at a time: the Status page and Team Tech Tools can both split it."""
    name = Path(group_dir).name
    if name in _busy:
        raise Busy(name)
    _busy.add(name)
    try:
        yield
    finally:
        _busy.discard(name)


#: In ``state.json``: why nothing but a person says which game a recording is.
HELD = "games_held"
CONFIRMED = "confirmed"  # in Team Tech Tools, and about to be made
SEVERAL = "several"  # on the schedule; a person has to say which are in it
REFUSED = "refused"  # confirmed, but they don't fit the recording
UNDATED = "undated"  # confirmed, but nothing says when the recording was made

UNUSABLE = (REFUSED, UNDATED)


def held(group_dir: str | Path) -> dict[str, Any]:
    """``why``, and for :data:`REFUSED` what is wrong in ``text``; else nothing. Kept on
    disk, so it also holds right after a restart."""
    path = Path(group_dir) / "state.json"
    state = read_json(str(path), {}) if path.is_file() else {}
    mark = state.get(HELD) if isinstance(state, dict) else None
    return mark if isinstance(mark, dict) else {}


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


async def spans_of(group: Path, storage: Path) -> list[Span]:
    """:func:`recorded_spans`, measuring the video when nothing else says its length."""
    from video_grouper.utils.ffmpeg_utils import get_video_duration

    spans = await asyncio.to_thread(recorded_spans, group, storage)
    if spans:
        return spans
    length = await get_video_duration(get_combined_video_path(str(group), str(storage)))
    return await asyncio.to_thread(recorded_spans, group, storage, length)


def length_of(spans: list[Span]) -> float:
    """How long the joined video is."""
    if not spans:
        return 0.0
    start, end, position = spans[-1]
    return position + (end - start).total_seconds()


def moment_at(spans: list[Span], position: float) -> datetime:
    """When the picture at *position* in the joined video was filmed."""
    start, _, video_start = next(
        (s for s in reversed(spans) if s[2] <= position), spans[0]
    )
    return start + timedelta(seconds=position - video_start)


def times_of(spans: list[Span], games: list[Game]) -> list[tuple[datetime, datetime]]:
    """When each game was filmed, as it is cut."""
    return [
        (moment_at(spans, game.start), moment_at(spans, game.end)) for game in games
    ]


def position_of(spans: list[Span], moment: datetime) -> float:
    """Where *moment* is in the joined video, or the nearest picture to it."""
    for start, end, position in spans:
        if moment <= end:
            return position + max(0.0, (moment - start).total_seconds())
    return length_of(spans)


def clock(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def read_games(text: str, length: float) -> list[Game]:
    """The games the page sent, earliest first, or a :class:`SplitError`. *length*:
    of the joined video."""
    try:
        games = [
            Game(
                " ".join(str(entry["opponent"]).split())[:100],
                int(float(entry["start"])),
                int(float(entry["end"])),
            )
            for entry in json.loads(text)
        ]
    except (KeyError, OverflowError, TypeError, ValueError) as exc:
        raise SplitError("Some game info is missing. Reload the page.") from exc
    return checked(games, length)


def checked(games: list[Game], length: float) -> list[Game]:
    """*games*, earliest first, if each can be cut out of a video of *length*."""
    if not 1 <= len(games) <= MAX_GAMES:
        raise SplitError(f"Enter between 1 and {MAX_GAMES} games.")
    for number, game in enumerate(games, 1):
        if game.opponent.lower() in ("", "unknown"):
            raise SplitError(f"Enter the opponent for game {number}.")
        if game.start < 0 or game.end > length + 1:
            raise SplitError(
                f"Game {number} starts or ends outside this recording. Check its times."
            )
        if game.end - game.start < MIN_SECONDS:
            raise SplitError(
                f"Game {number} needs to end at least a minute after it starts."
            )
    order = sorted(range(len(games)), key=lambda i: games[i].start)
    for before, after in zip(order, order[1:], strict=False):
        if games[before].end > games[after].start:
            first, second = sorted((before + 1, after + 1))
            raise SplitError(f"Games {first} and {second} overlap.")
    return [games[i] for i in order]


def part_of(group_dir: Path) -> Path | None:
    """The folder of the recording this game was split off from."""
    name = DirectoryState(str(group_dir)).part_of
    return Path(group_dir).parent / name if name else None


def link_video(source: Path, target: Path) -> None:
    """The same video in another folder, with the note of when it was filmed."""
    try:
        os.link(source, target)
    except OSError as exc:
        logger.info("No hard link for %s (%s): copying it", target, exc)
        # Keeps the time of change, which the note beside the video is checked against.
        shutil.copy2(source, target)
    note = source.with_name(source.name + ".timeline.json")
    if note.is_file():
        shutil.copy2(note, target.with_name(note.name))


def _reserve(storage: Path, start: datetime, source: Path) -> Path:
    while True:
        folder = storage / start.strftime("%Y.%m.%d-%H.%M.%S")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            if _left_over(folder, source):
                return folder
            start += timedelta(seconds=1)


def _left_over(folder: Path, source: Path) -> bool:
    """Made for the same game before Soccer-Cam stopped halfway. Using it again keeps
    the name under which the game may be registered already."""
    try:
        video, whole = (folder / source.name).stat(), source.stat()
    except OSError:
        return False
    return not (folder / "state.json").exists() and (
        (video.st_size, video.st_mtime_ns) == (whole.st_size, whole.st_mtime_ns)
    )


def prepare(group_dir: Path, storage: Path, starts: list[datetime]) -> list[Path]:
    """Folders with the joined video for the games that start at *starts*. Without a
    ``state.json`` nothing looks at them, until :func:`finish`."""
    source = Path(get_combined_video_path(str(group_dir), str(storage)))
    folders: list[Path] = []
    try:
        for start in starts:
            folders.append(_reserve(storage, start, source))
            if not (folders[-1] / source.name).exists():
                link_video(source, folders[-1] / source.name)
    except OSError:
        discard(folders)
        raise
    return folders


def discard(folders: list[Path]) -> None:
    """Remove the folders :func:`prepare` made."""
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)


def finish(
    group_dir: Path,
    storage: Path,
    games: list[Game],
    folders: list[Path],
    times: list[tuple[datetime, datetime]],
) -> None:
    """Save the details of every game. *times*: when each was filmed.

    The other games come first. If Soccer-Cam stops in between, the recording still
    waits for its details, and no game is lost."""
    files = json.loads((group_dir / "state.json").read_text("utf-8")).get("files", {})
    others = list(zip(games[1:], folders, times[1:], strict=True))
    for game, folder, _ in others:
        _enter(folder, storage, game)
    for game, folder, (start, end) in others:
        filmed = _filmed(files, start, end)
        state: dict[str, object] = {
            "status": "combined",
            "error_message": None,
            "part_of": group_dir.name,
            "files": filmed,
        }
        if game.registered:
            state |= {
                "ttt_recording_id": game.registered.recording_id,
                "ttt_recording_scope": game.registered.scope,
                "ttt_registered_files": sorted(
                    os.path.basename(path.replace("\\", "/")) for path in filmed
                ),
            }
        temporary = folder / "state.json.tmp"
        temporary.write_text(json.dumps(state, indent=4), encoding="utf-8")
        replace_file(str(temporary), str(folder / "state.json"))
    _enter(group_dir, storage, games[0])


def _enter(folder: Path, storage: Path, game: Game) -> None:
    enter_match_info(
        str(folder),
        str(storage),
        my_team_name=game.my_team_name,
        opponent_team_name=game.opponent,
        location=game.location,
        start_time_offset=clock(game.start),
        total_duration=clock(game.end - game.start),
        ttt_game=ttt_game(game.registered.game_id, game.registered.scope)
        if game.registered
        else None,
    )


def ttt_game(game_id: str | None, scope: dict[str, str]) -> dict[str, str]:
    """How ``match_info.ini`` names a game at Team Tech Tools."""
    if not game_id:
        return {}
    return {
        "ttt_game_id": game_id,
        "ttt_team_id": scope["team_id"],
        "ttt_endpoint": scope["endpoint"],
    }


def _filmed(files: dict, start: datetime, end: datetime) -> dict:
    """The camera files a game was filmed in: they say when its video was made."""

    def during(entry: dict) -> bool:
        try:
            first, last = (
                datetime.fromisoformat(entry[key]).replace(tzinfo=None)
                for key in ("start_time", "end_time")
            )
        except (KeyError, TypeError, ValueError):
            return False
        return first <= end + _MARGIN and last >= start - _MARGIN

    used = {
        path: entry
        for path, entry in files.items()
        if not entry.get("skip") and entry.get("status") != "skipped"
    }
    return {path: entry for path, entry in used.items() if during(entry)} or used
