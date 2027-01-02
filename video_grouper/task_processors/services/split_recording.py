"""Several games in one recording: each gets its own folder, because everything after
joining the files treats a folder as one game.

The first game stays in the recording's folder. Every other game gets a folder named
after the time it starts, with the same joined video (a hard link, which takes no
space), and waits there to be cut like any recording."""

import json
import logging
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from video_grouper.models import DirectoryState
from video_grouper.models.match_info import enter_match_info
from video_grouper.utils.atomic_json import replace_file
from video_grouper.utils.paths import get_combined_video_path

logger = logging.getLogger(__name__)

MAX_GAMES = 10
MIN_SECONDS = 60

#: A cut starts at the last whole picture before the chosen moment, which can be in the
#: camera file before it.
_MARGIN = timedelta(minutes=1)


class SplitError(ValueError):
    """What is wrong with the games, for the person who entered them."""


@dataclass(frozen=True)
class Game:
    """One game, in whole seconds of the joined video."""

    opponent: str
    start: int
    end: int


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


def _reserve(storage: Path, start: datetime) -> Path:
    while True:
        folder = storage / start.strftime("%Y.%m.%d-%H.%M.%S")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            start += timedelta(seconds=1)


def prepare(group_dir: Path, storage: Path, starts: list[datetime]) -> list[Path]:
    """Folders with the joined video for the games that start at *starts*. Without a
    ``state.json`` nothing looks at them, until :func:`finish`."""
    source = Path(get_combined_video_path(str(group_dir), str(storage)))
    folders: list[Path] = []
    try:
        for start in starts:
            folders.append(_reserve(storage, start))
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
    *,
    my_team_name: str,
    location: str,
) -> None:
    """Save the details of every game. *times*: when each was filmed.

    The other games come first. If Soccer-Cam stops in between, the recording still
    waits for its details, and no game is lost."""
    files = json.loads((group_dir / "state.json").read_text("utf-8")).get("files", {})
    others = list(zip(games[1:], folders, times[1:], strict=True))
    for game, folder, _ in others:
        _enter(folder, storage, game, my_team_name, location)
    for _, folder, (start, end) in others:
        state = {
            "status": "combined",
            "error_message": None,
            "part_of": group_dir.name,
            "files": _filmed(files, start, end),
        }
        temporary = folder / "state.json.tmp"
        temporary.write_text(json.dumps(state, indent=4), encoding="utf-8")
        replace_file(str(temporary), str(folder / "state.json"))
    _enter(group_dir, storage, games[0], my_team_name, location)


def _enter(
    folder: Path, storage: Path, game: Game, my_team_name: str, location: str
) -> None:
    enter_match_info(
        str(folder),
        str(storage),
        my_team_name=my_team_name,
        opponent_team_name=game.opponent,
        location=location,
        start_time_offset=clock(game.start),
        total_duration=clock(game.end - game.start),
    )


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
