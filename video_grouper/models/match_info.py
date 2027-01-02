"""
Match information model for soccer game metadata.
"""

import configparser
import locale
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from video_grouper.utils.paths import (
    get_match_info_dist_path,
    get_match_info_path,
    resolve_path,
)

logger = logging.getLogger(__name__)

# YouTube refuses a longer title.
MAX_YOUTUBE_TITLE_CHARS = 100


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _group_dir_date(group_dir: str) -> datetime | None:
    """The local date a recording folder (``YYYY.MM.DD-HH.MM.SS``) is named for."""
    name = os.path.basename(os.path.abspath(group_dir))
    try:
        return datetime.strptime(name, "%Y.%m.%d-%H.%M.%S")
    except ValueError:
        return None


def _match_date(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def _read_config(path: str) -> configparser.ConfigParser:
    """The file's contents, read as UTF-8 or, from an older version, in the
    computer's own encoding."""
    config = configparser.ConfigParser()
    try:
        config.read(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        config = configparser.ConfigParser()
        with open(path, encoding=locale.getencoding(), errors="replace") as f:
            config.read_file(f)
    return config


def _write_config(path: str, config: configparser.ConfigParser) -> None:
    """Replace the file in one step, so no reader sees half of it."""
    fd, tmp = tempfile.mkstemp(
        dir=os.path.dirname(path), prefix=".match_info.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            config.write(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


@dataclass  # Removed frozen=True to allow direct field assignment
class MatchInfo:
    """Represents match information from match_info.ini file."""

    my_team_name: str
    opponent_team_name: str
    location: str
    start_time_offset: str = ""
    total_duration: str = ""
    date: datetime | None = None
    # The TTT game this recording was matched to (TTT schedule source only). Reported back to
    # TTT so the video attaches to that game instead of TTT re-matching on time.
    ttt_game_id: str = ""
    full_capture: bool = False
    ttt_team_id: str = ""
    ttt_endpoint: str = ""
    # Someone gave the details on the status page. They stand: no schedule, phone
    # answer or whistle found later changes them, and the video keeps its end.
    entered: bool = False
    # Someone also set where the game ends: the video is cut there.
    end_entered: bool = False

    def __hash__(self):
        """Make MatchInfo hashable so it can be used in sets and as dictionary keys."""
        return hash(
            (
                self.my_team_name,
                self.opponent_team_name,
                self.location,
                self.start_time_offset,
                self.total_duration,
            )
        )

    def __eq__(self, other):
        """Define equality for MatchInfo objects."""
        if not isinstance(other, MatchInfo):
            return False
        return (
            self.my_team_name == other.my_team_name
            and self.opponent_team_name == other.opponent_team_name
            and self.location == other.location
            and self.start_time_offset == other.start_time_offset
            and self.total_duration == other.total_duration
        )

    @classmethod
    def from_config(cls, config: configparser.ConfigParser) -> Optional["MatchInfo"]:
        """Create a MatchInfo object from a ConfigParser object.

        Args:
            config: The ConfigParser object containing match information

        Returns:
            A MatchInfo object or None if the config is invalid
        """
        try:
            if not config.has_section("MATCH"):
                return None

            return cls(
                my_team_name=config.get("MATCH", "my_team_name", fallback=""),
                opponent_team_name=config.get(
                    "MATCH", "opponent_team_name", fallback=""
                ),
                location=config.get("MATCH", "location", fallback=""),
                start_time_offset=config.get("MATCH", "start_time_offset", fallback=""),
                total_duration=config.get("MATCH", "total_duration", fallback=""),
                ttt_game_id=config.get("MATCH", "ttt_game_id", fallback=""),
                full_capture=config.get("MATCH", "full_capture", fallback="").lower()
                == "true",
                ttt_team_id=config.get("MATCH", "ttt_team_id", fallback=""),
                ttt_endpoint=config.get("MATCH", "ttt_endpoint", fallback=""),
                entered=config.get("MATCH", "entered", fallback="").lower() == "true",
                end_entered=config.get("MATCH", "end_entered", fallback="").lower()
                == "true",
                date=_match_date(config.get("MATCH", "date", fallback="")),
            )
        except (configparser.Error, KeyError) as e:
            logger.error(f"Error creating MatchInfo from config: {e}")
            return None

    @classmethod
    def from_file(cls, file_path: str) -> Optional["MatchInfo"]:
        """Create a MatchInfo object from a match_info.ini file.

        Args:
            file_path: The path to the match_info.ini file

        Returns:
            A MatchInfo object or None if the file is invalid
        """
        if not os.path.exists(file_path):
            logger.error(f"Match info file not found: {file_path}")
            return None

        try:
            config = _read_config(file_path)
            match_info = cls.from_config(config)
            if match_info is not None and match_info.date is None:
                match_info.date = _group_dir_date(os.path.dirname(file_path))
            return match_info
        except configparser.Error as e:
            logger.error(f"Error parsing match info file {file_path}: {e}")
            return None

    @classmethod
    def get_or_create(
        cls,
        group_dir: str,
        storage_path: str | None = None,
    ) -> tuple[Optional["MatchInfo"], configparser.ConfigParser]:
        """Get an existing MatchInfo object or create a new one with default values.

        Args:
            group_dir: The group directory path
            storage_path: The storage path

        Returns:
            A tuple of (MatchInfo object or None, ConfigParser object)
        """
        if storage_path is None:
            storage_path = os.path.dirname(os.path.abspath(group_dir))

        match_info_path = get_match_info_path(group_dir, storage_path)
        config = configparser.ConfigParser()

        # Create the file if it doesn't exist
        if not os.path.exists(match_info_path):
            if not os.path.exists(resolve_path(group_dir, storage_path)):
                os.makedirs(resolve_path(group_dir, storage_path))

            # Try to copy from dist file if available
            source_dist_path = get_match_info_dist_path()
            if os.path.exists(source_dist_path):
                try:
                    with (
                        open(source_dist_path) as src,
                        open(match_info_path, "w") as dest,
                    ):
                        dest.write(src.read())
                except Exception as e:
                    logger.error(f"Failed to create match_info.ini from dist: {e}")
            else:
                # Create empty file
                with open(match_info_path, "w") as f:
                    config.write(f)

        # Read the config
        config = _read_config(match_info_path)

        # Ensure the MATCH section exists
        if "MATCH" not in config:
            config["MATCH"] = {}
            _write_config(match_info_path, config)

        # Create the MatchInfo object
        match_info = cls.from_config(config)
        return match_info, config

    @classmethod
    def update_team_info(
        cls, group_dir: str, team_info: dict, storage_path: str | None = None
    ) -> Optional["MatchInfo"]:
        """Update team information in the match_info.ini file.

        Args:
            group_dir: The group directory path
            team_info: Dictionary with team information (team_name, opponent_name, location)

        Returns:
            Updated MatchInfo object or None if the update failed
        """
        if storage_path is None:
            storage_path = os.path.dirname(os.path.abspath(group_dir))

        match_info_path = get_match_info_path(group_dir, storage_path)
        match_info, config = cls.get_or_create(group_dir, storage_path)
        if match_info and match_info.entered:
            logger.info("Keeping the game details entered for %s", group_dir)
            return match_info

        # Update the config with team information
        if team_info:
            if "my_team_name" in team_info:
                config["MATCH"]["my_team_name"] = team_info["my_team_name"]
                logger.info(
                    f"Updated match_info.ini with my_team_name: {team_info['my_team_name']}"
                )

            if "opponent_team_name" in team_info:
                config["MATCH"]["opponent_team_name"] = team_info["opponent_team_name"]
                logger.info(
                    f"Updated match_info.ini with opponent_team_name: {team_info['opponent_team_name']}"
                )

            if "location" in team_info:
                config["MATCH"]["location"] = team_info["location"]
                logger.info(
                    f"Updated match_info.ini with location: {team_info['location']}"
                )

            # A schedule match always states its TTT game ("" = none), so a
            # re-match to a non-TTT game clears an id from an earlier match.
            if "ttt_game_id" in team_info:
                if team_info["ttt_game_id"]:
                    config["MATCH"]["ttt_game_id"] = team_info["ttt_game_id"]
                else:
                    config["MATCH"].pop("ttt_game_id", None)
                match = config["MATCH"]
                for field in ("ttt_team_id", "ttt_endpoint"):
                    if team_info.get(field):
                        match[field] = team_info[field]
                    else:
                        match.pop(field, None)
                if team_info.get("full_capture") == "true" and not (
                    match.get("start_time_offset") or match.get("total_duration")
                ):
                    match["start_time_offset"] = "00:00:00"
                    match["full_capture"] = "true"
                elif team_info.get("full_capture") != "true":
                    match.pop("full_capture", None)

        # Ensure required fields exist with default values if not set
        if "my_team_name" not in config["MATCH"]:
            config["MATCH"]["my_team_name"] = "My Team"
        if "opponent_team_name" not in config["MATCH"]:
            config["MATCH"]["opponent_team_name"] = "Opponent"
        if "location" not in config["MATCH"]:
            config["MATCH"]["location"] = "Location"

        # Write the updated config back to the file
        _write_config(match_info_path, config)

        # Return the updated MatchInfo object
        return cls.from_config(config)

    @classmethod
    def update_game_times(
        cls,
        group_dir: str,
        start_time_offset: str | None = None,
        total_duration: str | None = None,
        storage_path: str | None = None,
        *,
        replace_entered: bool = False,
    ) -> Optional["MatchInfo"]:
        """Update game timing information in the match_info.ini file.

        Args:
            group_dir: The group directory path
            start_time_offset: The start time offset string (e.g., "00:05:30")
            total_duration: The total duration string (e.g., "01:30:00")
            replace_entered: Someone asked for this change, so it also applies to
                details entered on the status page

        Returns:
            Updated MatchInfo object or None if the update failed
        """
        if storage_path is None:
            storage_path = os.path.dirname(os.path.abspath(group_dir))

        match_info_path = get_match_info_path(group_dir, storage_path)
        match_info, config = cls.get_or_create(group_dir, storage_path)
        if match_info and match_info.entered and not replace_entered:
            logger.info("Keeping the game details entered for %s", group_dir)
            return match_info

        # Update the config with timing information
        if start_time_offset is not None:
            config["MATCH"].pop("full_capture", None)
            config["MATCH"]["start_time_offset"] = start_time_offset
            logger.info(
                f"Updated match_info.ini with start_time_offset: {start_time_offset}"
            )

        if total_duration is not None:
            config["MATCH"].pop("full_capture", None)
            config["MATCH"]["total_duration"] = total_duration
            logger.info(f"Updated match_info.ini with total_duration: {total_duration}")

        # Write the updated config back to the file
        _write_config(match_info_path, config)

        # Return the updated MatchInfo object
        return cls.from_config(config)

    def get_team_info(self) -> dict:
        """Get team information as a dictionary (keys expected by tests)."""
        return {
            "team_name": self.my_team_name,
            "opponent_name": self.opponent_team_name,
            "location": self.location,
        }

    def is_populated(self) -> bool:
        """Check if all required fields are populated.

        A field of ``"Unknown"`` (any case) counts as NOT populated — it is
        the sentinel the NTFY fallback writes when the user hasn't confirmed
        the opponent, and treating it as populated would cause
        ``populate_match_info_from_apis`` to skip the PlayMetrics lookup and
        leave "Unknown" baked in permanently.

        Returns:
            True if all fields are filled with real values, False otherwise
        """
        required_fields = [
            self.my_team_name,
            self.opponent_team_name,
            self.location,
            self.start_time_offset,
        ]
        return all(
            field.strip() and field.strip().lower() != "unknown"
            for field in required_fields
        )

    def get_total_duration_seconds(self) -> int:
        """Get the total duration in seconds.

        Returns:
            Total duration in seconds, or 0 if not set or invalid
        """
        if not self.total_duration:
            return 90 * 60  # default
        try:
            # Parse duration in format HH:MM:SS
            parts = self.total_duration.split(":")
            if len(parts) == 3:
                hours, minutes, seconds = map(int, parts)
                return hours * 3600 + minutes * 60 + seconds
            elif len(parts) == 2:
                minutes, seconds = map(int, parts)
                return minutes * 60 + seconds
            else:
                return int(self.total_duration)
        except (ValueError, TypeError):
            logger.warning(f"Invalid total_duration format: {self.total_duration}")
            return 90 * 60

    def get_start_offset(self) -> str:
        """Get the start offset in a standard format.

        Returns:
            Start offset string in HH:MM:SS format
        """
        if not self.start_time_offset:
            return ""
        parts = self.start_time_offset.split(":")
        if len(parts) == 2:
            return f"00:{self.start_time_offset}"
        elif len(parts) == 3:
            return self.start_time_offset
        else:
            return ""

    def get_sanitized_names(self) -> tuple[str, str, str]:
        """Get sanitized team names and location for use in file names.

        Returns:
            Tuple of (my_team_name, opponent_team_name, location) with special characters removed
        """

        def sanitize(name: str) -> str:
            # Remove or replace special characters that aren't valid in file names
            return re.sub(r'[<>:"/\\|?*]', "_", name)

        return (
            sanitize(self.my_team_name),
            sanitize(self.opponent_team_name),
            sanitize(self.location),
        )

    def get_youtube_title(self, video_type: str) -> str:
        """Generate a YouTube title for the video.

        ``<my team> vs <opponent> – <date> – Full Field``: the date is left
        out when it is not known, and the suffix is only on the full-field
        video. Too long for YouTube, the team names are shortened, never the
        date or the suffix.

        Args:
            video_type: Type of video ("processed", "raw", etc.)

        Returns:
            YouTube title string
        """
        tail = f" – {self.date:%Y-%m-%d}" if self.date else ""
        if video_type == "raw":
            tail += " – Full Field"
        mine, theirs = self.my_team_name, self.opponent_team_name
        room = MAX_YOUTUBE_TITLE_CHARS - len(tail) - len(" vs ")
        if len(mine) + len(theirs) > room:
            mine = _shorten(mine, max(room // 2, room - len(theirs)))
            theirs = _shorten(theirs, room - len(mine))
        return f"{mine} vs {theirs}{tail}"

    def get_youtube_description(self, video_type: str) -> str:
        """Generate a YouTube description for the video.

        Args:
            video_type: Type of video ("processed", "raw", etc.)

        Returns:
            YouTube description string
        """
        description_parts = [
            f"Soccer match: {self.my_team_name} vs {self.opponent_team_name}",
            f"Location: {self.location}",
        ]

        if video_type == "raw":
            description_parts.append("Full field view - unedited footage")
        else:
            description_parts.append("Processed with automated camera tracking")

        return "\n".join(description_parts)

    def save(self) -> None:
        """Save the current state back to the match_info.ini file."""
        match_info_path = (
            get_match_info_path(
                self.group_dir, os.path.dirname(os.path.abspath(self.group_dir))
            )
            if hasattr(self, "group_dir")
            else None
        )
        if not match_info_path:
            # If we don't have group_dir, we can't save
            logger.warning("Cannot save MatchInfo: no group_dir available")
            return

        # Update the fields this object owns and keep every other key already in
        # the file (date/time, ttt_game_id, ...): rebuilding the section from a
        # fixed list silently dropped whatever the schedule match had written.
        config = configparser.ConfigParser()
        if os.path.exists(match_info_path):
            config = _read_config(match_info_path)
        if "MATCH" not in config:
            config["MATCH"] = {}
        if config.getboolean("MATCH", "entered", fallback=False):
            logger.info("Keeping the game details entered in %s", match_info_path)
            return
        config["MATCH"].update(
            {
                "my_team_name": self.my_team_name,
                "opponent_team_name": self.opponent_team_name,
                "location": self.location,
                "start_time_offset": self.start_time_offset,
                "total_duration": self.total_duration,
            }
        )
        if self.ttt_game_id:
            config["MATCH"]["ttt_game_id"] = self.ttt_game_id
        if self.full_capture:
            config["MATCH"]["full_capture"] = "true"
        else:
            config["MATCH"].pop("full_capture", None)
        if self.ttt_team_id and self.ttt_endpoint:
            config["MATCH"]["ttt_team_id"] = self.ttt_team_id
            config["MATCH"]["ttt_endpoint"] = self.ttt_endpoint

        _write_config(match_info_path, config)

        logger.info(
            f"Saved match_info.ini with start_time_offset: {self.start_time_offset}"
        )


#: Game details for a camera test with no scheduled game: processed from the
#: recording's first frame.
TEST_MATCH_DETAILS = {
    "my_team_name": "Camera Test",
    "opponent_team_name": "Practice",
    "location": "Home",
    "start_time_offset": "00:00",
}


def fill_test_match_info(group_dir: str, storage_path: str) -> None:
    """Fill the blank (or Unknown) game details of *group_dir* with
    :data:`TEST_MATCH_DETAILS`, keeping everything already set."""
    path = get_match_info_path(group_dir, storage_path)
    config = _read_config(path)
    if "MATCH" not in config:
        config["MATCH"] = {}
    match = config["MATCH"]
    for key, value in TEST_MATCH_DETAILS.items():
        current = (match.get(key) or "").strip()
        if not current or current.lower() == "unknown":
            match[key] = value
    match["entered"] = "true"
    _write_config(path, config)


def enter_match_info(
    group_dir: str,
    storage_path: str,
    *,
    my_team_name: str,
    opponent_team_name: str,
    location: str,
    start_time_offset: str,
    total_duration: str | None = None,
    ttt_game: dict[str, str] | None = None,
) -> None:
    """Save the details someone gave for a waiting recording. With *total_duration*
    its video ends there. *ttt_game*: the ``ttt_game_id``, ``ttt_team_id`` and
    ``ttt_endpoint`` of its game, or empty for none; left out, a game found before
    stays while the opponent is the same."""
    path = get_match_info_path(group_dir, storage_path)
    config = _read_config(path)
    if "MATCH" not in config:
        config["MATCH"] = {}
    match = config["MATCH"]
    other = (match.get("opponent_team_name") or "").strip() != opponent_team_name
    if other or ttt_game is not None:
        # Another game than the schedule named: don't attach the video to that one.
        for key in ("ttt_game_id", "ttt_team_id", "ttt_endpoint"):
            match.pop(key, None)
    match.update(ttt_game or {})
    if total_duration is not None:
        match["total_duration"] = total_duration
        match["end_entered"] = "true"
        match.pop("full_capture", None)
    for key, value in {
        "my_team_name": my_team_name,
        "opponent_team_name": opponent_team_name,
        "location": location,
        "start_time_offset": start_time_offset,
        "entered": "true",
    }.items():
        match[key] = value.replace("%", "%%")  # "%" is special in this format
    _write_config(path, config)


def details_entered(group_dir: str) -> bool:
    """Whether someone gave this recording's details on the status page."""
    path = os.path.join(group_dir, "match_info.ini")
    info = MatchInfo.from_file(path) if os.path.isfile(path) else None
    return bool(info and info.entered)
