"""The games a person confirmed at Team Tech Tools for a recording: Soccer-Cam keeps the
whole recording as the one game they chose, or makes a video of each of several.

Every read is a request, so a recording is asked about once when it is joined, and again
only when the schedule counter of the check-in has moved. Never on a timer."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from video_grouper.integrations.device_link import SCHEDULE, RemoteChanges, VersionWatch
from video_grouper.integrations.recordings.base import (
    ConfirmedGame,
    ConfirmedGames,
    IRecordingSink,
    RecordingPart,
    SplitConflict,
)
from video_grouper.models import DirectoryState, MatchInfo
from video_grouper.models.match_info import details_entered, enter_match_info
from video_grouper.task_processors.services import split_recording
from video_grouper.task_processors.services.split_recording import (
    Game,
    SplitError,
    UndatedError,
)
from video_grouper.utils.paths import get_match_info_path

logger = logging.getLogger(__name__)

#: Kept before the kickoff and after the final whistle, in seconds.
BESIDE_GAME = timedelta(minutes=1)

#: A phone message that could not be sent is tried again after this many seconds.
TELL_AGAIN = 3600.0
#: What the phone says about a recording that waits for a person.
MESSAGES = {
    split_recording.SEVERAL: (
        "Which games are in this recording?",
        "More than one game was on the schedule while you were recording. Choose the "
        "games in Team Tech Tools, or enter them on the Status page in Soccer-Cam.",
    ),
    split_recording.REFUSED: (
        "Check the games in this recording",
        "{text} Fix the games in Team Tech Tools, or enter them on the Status page in "
        "Soccer-Cam.",
    ),
    split_recording.UNDATED: (
        "Check the games in this recording",
        "Soccer-Cam can't tell when this recording was made. Enter the games on the "
        "Status page in Soccer-Cam.",
    ),
}


class ConfirmedGamesService:
    def __init__(
        self,
        storage: Path,
        recordings: IRecordingSink,
        changes: RemoteChanges,
        *,
        timezone: str | None = None,
        resume: Callable[[str], Awaitable[None]] | None = None,
        cancel_questions: Callable[[str], None] | None = None,
        allow_questions: Callable[[str], None] | None = None,
        cutting: Callable[[str], bool] = lambda group_dir: False,
        several: Callable[[str], bool] = lambda group_dir: False,
        notify: Callable[[str, str], Awaitable[bool]] | None = None,
    ):
        """*resume* goes on with a recording that has its details; *cancel_questions*
        drops what the phone is asked about one, and *allow_questions* takes that back;
        *cutting* says that its video is being cut, or about to be; *several* that more than one game was
        on the schedule during it (without a request); *notify* sends a message to the
        phone."""
        self._storage = Path(storage)
        self._recordings = recordings
        self._changes = changes
        self._timezone = timezone
        self._resume = resume
        self._cancel_questions = cancel_questions
        self._allow_questions = allow_questions
        self._cutting = cutting
        self._several = several
        self._notify = notify
        self._watches: dict[str, VersionWatch] = {}
        self._told_at: dict[str, float] = {}

    async def follow(self, group_dir: str) -> bool:
        """Do what was confirmed for a joined recording. False when it is for others
        (the schedule, the phone, the whistle) to say which game it is. They may not when
        games are confirmed that couldn't be made yet, or when several are on the
        schedule: each of them would make one game of it."""
        group = Path(group_dir)
        name = group.name
        if not self._waits(group) or self._cutting(str(group)):
            self._watches.pop(name, None)
            self._hold(group, None)
            return False
        watch = self._watches.setdefault(name, self._changes.watch(SCHEDULE))
        # No counter yet: the first check-in brings it, and asking now would mean
        # asking twice.
        if watch.version is not None and watch.due():
            try:
                with split_recording.working_on(group):
                    if await self._read_and_follow(group, watch):
                        return True
            except split_recording.Busy:
                return True
        return await self._waits_for_person(group)

    async def _waits_for_person(self, group: Path) -> bool:
        why = split_recording.held(group).get("why")
        if why in (None, split_recording.SEVERAL):
            info = self._info(group)
            # One whose details were known before is not taken back.
            known = why is None and info is not None and info.is_populated()
            several = not known and self._several(str(group))
            self._hold(group, split_recording.SEVERAL if several else None)
            if not several:
                return False
        await self._tell(group)
        return True

    def _hold(self, group: Path, why: str | None, text: str = "") -> None:
        mark = split_recording.held(group)
        if (mark.get("why"), mark.get("text", "")) == (why, text):
            return
        state = DirectoryState(str(group), str(self._storage))
        state._update_state_field(
            split_recording.HELD, {"why": why, "text": text} if why else None
        )
        self._told_at.pop(group.name, None)
        if why:
            logger.info("%s waits for its games (%s) %s", group.name, why, text)
            if self._cancel_questions:
                self._cancel_questions(str(group))
        elif self._allow_questions:
            self._allow_questions(str(group))

    async def _tell(self, group: Path) -> None:
        mark = split_recording.held(group)
        if self._notify is None or mark.get("told") or mark.get("why") not in MESSAGES:
            return
        now = time.monotonic()
        if now < self._told_at.get(group.name, 0.0):
            return
        self._told_at[group.name] = now + TELL_AGAIN
        title, text = MESSAGES[mark["why"]]
        if await self._notify(title, text.format(text=mark.get("text", ""))):
            DirectoryState(str(group), str(self._storage))._update_state_field(
                split_recording.HELD, {**mark, "told": True}
            )

    def _info(self, group: Path) -> MatchInfo | None:
        path = Path(get_match_info_path(str(group), str(self._storage)))
        return MatchInfo.from_file(str(path)) if path.is_file() else None

    def _waits(self, group: Path) -> bool:
        state = DirectoryState(str(group), str(self._storage))
        return (
            state.status == "combined"
            and not state.part_of
            and not details_entered(str(group))
        )

    async def _read_and_follow(self, group: Path, watch: VersionWatch) -> bool:
        """True when the games were made, or the one game was taken."""
        name = group.name
        try:
            confirmed = await self._recordings.confirmed_games(str(group))
        except Exception as exc:  # noqa: BLE001 -- asked again later, others go on
            logger.warning("Could not ask which games %s holds: %s", name, exc)
            watch.failed()
            return False
        if not confirmed or not confirmed.games:
            watch.done()
            # Several on the schedule is looked at next, and told about only once.
            if split_recording.held(group).get("why") != split_recording.SEVERAL:
                self._hold(group, None)
            return False
        try:
            if len(confirmed.games) == 1:
                folders = [group]
                self._keep_whole(group, confirmed.games[0])
            else:
                folders = [group, *await self._split(group, confirmed)]
        except UndatedError:
            logger.warning("Nothing says when %s was made", name)
            watch.done()
            self._hold(group, split_recording.UNDATED)
            return False
        except SplitError as exc:
            # Only another answer can help, and that moves the counter.
            logger.warning("The games confirmed for %s don't fit: %s", name, exc)
            watch.done()
            self._hold(group, split_recording.REFUSED, str(exc))
            return False
        except Exception as exc:  # noqa: BLE001 -- SplitConflict, no connection, a full drive
            logger.warning("Could not follow the games of %s yet: %s", name, exc)
            watch.failed()
            self._hold(group, split_recording.CONFIRMED)
            return False
        watch.done()
        self._hold(group, None)
        if self._cancel_questions:
            self._cancel_questions(str(group))
        if self._resume:
            for folder in folders:
                await self._resume(str(folder))
        return True

    def _details(self, group: Path, game: ConfirmedGame) -> dict[str, str]:
        """With every field filled in, or the recording would wait for the rest."""
        info = self._info(group)
        known = info.my_team_name.strip() if info else ""
        return {
            "my_team_name": game.team_name or known or "My Team",
            "opponent": game.opponent_name or "Opponent unspecified",
            "location": game.location or "Field unspecified",
        }

    def _keep_whole(self, group: Path, game: ConfirmedGame) -> None:
        """A start that is known already stays: the phone or the whistle gave it, and a
        game that is cut again was cut there."""
        info = self._info(group)
        start = info.start_time_offset.strip() if info else ""
        details = self._details(group, game)
        scope = DirectoryState(str(group), str(self._storage)).ttt_recording_scope
        if not self._waits(group):
            raise RuntimeError("it has its details by now")
        enter_match_info(
            str(group),
            str(self._storage),
            my_team_name=details["my_team_name"],
            opponent_team_name=details["opponent"],
            location=details["location"],
            start_time_offset=start or "00:00:00",
            ttt_game=split_recording.ttt_game(game.game_id, scope or {}),
        )
        logger.info("%s is the confirmed game %s", group.name, game.game_id)

    async def _split(self, group: Path, confirmed: ConfirmedGames) -> list[Path]:
        """Every game is registered before anything is cut."""
        spans = await split_recording.spans_of(group, self._storage)
        files = DirectoryState(str(group), str(self._storage)).files.values()
        if not spans or not any(f.start_time and not f.skip for f in files):
            raise UndatedError
        cuts = self._cuts(confirmed.games)
        games = split_recording.checked(
            [
                Game(
                    start=int(split_recording.position_of(spans, start)),
                    end=int(split_recording.position_of(spans, end)),
                    opponent=details["opponent"],
                    my_team_name=details["my_team_name"],
                    location=details["location"],
                )
                for details, (start, end) in zip(
                    (self._details(group, game) for game in confirmed.games),
                    cuts,
                    strict=True,
                )
            ],
            split_recording.length_of(spans),
        )
        times = split_recording.times_of(spans, games)
        folders = await asyncio.to_thread(
            split_recording.prepare, group, self._storage, [t[0] for t in times[1:]]
        )
        try:
            games = [
                replace(
                    game,
                    registered=await self._recordings.register_part(
                        str(group),
                        RecordingPart(
                            folder.name,
                            start,
                            end,
                            version=confirmed.version,
                            game_id=known.game_id,
                        ),
                    ),
                )
                for game, known, folder, (start, end) in zip(
                    games, confirmed.games, [group, *folders], times, strict=True
                )
            ]
            if not self._waits(group):
                raise RuntimeError("it has its details by now")
            split_recording.finish(group, self._storage, games, folders, times)
        except BaseException:
            split_recording.discard(folders)
            raise
        logger.info("%s holds %d confirmed games", group.name, len(games))
        return folders

    def _cuts(
        self, games: tuple[ConfirmedGame, ...]
    ) -> list[tuple[datetime, datetime]]:
        """A minute more on each side, but never into the next game."""
        cuts: list[tuple[datetime, datetime]] = []
        for i, game in enumerate(games):
            if game.start is None or game.end is None:
                raise SplitError("One of the games is missing a start or end time.")
            start, end = game.start - BESIDE_GAME, game.end + BESIDE_GAME
            if cuts:
                start = max(start, cuts[-1][1])
            following = games[i + 1].start if i + 1 < len(games) else None
            cuts.append((start, min(end, following) if following else end))
        return [(self._camera_time(a), self._camera_time(b)) for a, b in cuts]

    def _camera_time(self, moment: datetime) -> datetime:
        """In the camera's own time, like the times of its files."""
        try:
            zone = ZoneInfo(self._timezone) if self._timezone else None
        except (ZoneInfoNotFoundError, ValueError):
            zone = None  # the PC's zone, as when times are sent
        return moment.astimezone(zone).replace(tzinfo=None)

    async def holds_several(self, group: Path) -> bool:
        """Several games are confirmed for it. False when that can't be asked now."""
        try:
            known = await self._recordings.confirmed_games(str(group))
        except Exception as exc:  # noqa: BLE001 -- the person's answer counts then
            logger.warning("Could not ask which games %s holds: %s", group.name, exc)
            return False
        return known is not None and len(known.games) > 1

    async def report(
        self,
        group: Path,
        games: list[Game],
        folders: list[Path],
        times: list[tuple[datetime, datetime]],
    ) -> list[Game]:
        """Tell Team Tech Tools about games someone set on the Status page. Without an
        answer they are made all the same. Raises SplitConflict when other games were
        confirmed there."""
        try:
            known = await self._recordings.confirmed_games(str(group))
        except Exception as exc:  # noqa: BLE001 -- the split doesn't depend on it
            logger.warning("Could not report the games of %s: %s", group.name, exc)
            return games
        if known is None:
            return games
        if len(known.games) > 1:
            raise SplitConflict(group.name)
        info = self._info(group)
        reported = []
        for i, (game, folder, (start, end)) in enumerate(
            zip(games, [group, *folders], times, strict=True)
        ):
            same = info and not i and info.opponent_team_name.strip() == game.opponent
            part = RecordingPart(
                folder.name,
                start,
                end,
                game_id=(info.ttt_game_id or None) if info and same else None,
            )
            try:
                registered = await self._recordings.register_part(str(group), part)
                game = replace(game, registered=registered)
            except SplitConflict:
                raise
            except Exception as exc:  # noqa: BLE001 -- as above
                logger.warning("Could not report %s: %s", folder.name, exc)
            reported.append(game)
        return reported
