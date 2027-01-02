from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from ..utils.atomic_json import replace_file
from ..utils.locking import FileLock
from ..utils.paths import get_state_file_path
from ..utils.recording_timeline import CameraSpan
from .recording_file import RecordingFile

logger = logging.getLogger(__name__)

# A recording is settled when we will never need to fetch it from the camera
# again: either we have the bytes (or something derived from them), or we
# deliberately gave up on it. The camera poller's watermark may only advance
# over settled recordings, which is what makes "at or before the watermark"
# mean "done" rather than merely "seen".
#
# Kept as one name shared with the poller's _file_needs_download so the two
# can't drift: a status that means "done" to one and "needs download" to the
# other would make the poller re-queue everything behind the watermark.
#
# Split in two because the halves answer different questions. A file in
# DOWNLOADED_FILE_STATUSES got here by succeeding; one in
# GAVE_UP_FILE_STATUSES got here by failing and being let go. skip_download
# refuses the first (there is nothing to give up on) and accepts the second.
DOWNLOADED_FILE_STATUSES = frozenset(
    {
        "downloaded",
        "combined",
        "trimmed",
        "ball_tracking_complete",
        "pipeline_complete",
        "complete",
        # Uploaded and moved off local disk. The bytes are deliberately gone;
        # their absence must never be read as "never downloaded".
        "archived",
    }
)
# The terminal status a *person* sets on a download they have chosen to give
# up on (the dashboard's "Downloads that keep failing" Skip button, or the TTT
# command that calls the same function). Nothing else sets it.
SKIPPED_FILE_STATUS = "skipped"
GAVE_UP_FILE_STATUSES = frozenset(
    {
        SKIPPED_FILE_STATUS,
        # Retries exhausted and the camera confirms it no longer has the file.
        # Settled in the sense that matters here: we are never fetching it, so
        # it must not hold the watermark (and every later game) hostage.
        "abandoned",
    }
)
SETTLED_FILE_STATUSES = DOWNLOADED_FILE_STATUSES | GAVE_UP_FILE_STATUSES
# The group status for a group whose every file a person skipped: nothing is
# left to download, combine, trim or upload. Set by skip_download when the
# last remaining file is skipped, and by the StateAuditor for a group already
# in that state on disk. It is derived ("every file is skipped"), so the
# auditor reopens the group if a file that is not skipped joins it later.
SKIPPED_GROUP_STATUS = "skipped"
# The group's videos are on YouTube but YouTube will not play them; the reason
# is in error_message. Its availability is re-checked now and then, so a claim
# that is released later still gets the game published.
UPLOAD_BLOCKED_STATUS = "upload_blocked"
# Group-level statuses that settle every file inside them regardless of the
# individual file status — the group as a whole is finished with the camera.
#
# This is exactly the set of groups the StateAuditor treats as past the
# download phase (it imports this name), and DownloadProcessor refuses to
# fetch into them too. The two must agree: a stale non-terminal file entry in
# a combined group (the camera re-listing an in-progress "_000000_" segment
# under its final name) is never re-queued and never abandoned, so if the
# watermark still waited on it, it would wait forever — and hold every later
# game's archive with it. Nothing is lost by passing it: nothing can download
# into a group at these statuses anyway.
SETTLED_GROUP_STATUSES = frozenset(
    {
        "combined",
        "trimmed",
        "ball_tracking_complete",
        "pipeline_complete",
        "complete",
        "not_a_game",
        # Uploaded and moved off local disk. Its files are *supposed* to be
        # missing locally; re-fetching them would undo the archive.
        "archived",
        SKIPPED_GROUP_STATUS,
        # Uploaded, but YouTube will not play it (Content ID block, rejection,
        # failed processing). Nothing left to download either way.
        UPLOAD_BLOCKED_STATUS,
    }
)
# File statuses a person may skip. Anything with bytes is refused (nothing to
# give up on); "downloading" is refused because an attempt is in flight right
# now — wait for it to fail. "abandoned" is accepted so a person can put their
# name on a give-up the downloader already made.
SKIPPABLE_FILE_STATUSES = frozenset({"pending", "download_failed", "abandoned"})

# Group directory names, as the camera poller creates them.
_GROUP_DIR_FORMAT = "%Y.%m.%d-%H.%M.%S"


MAX_SKIP_REASON_CHARS = 200


def _is_skipped(rec: RecordingFile) -> bool:
    """A person gave up on this file (``skip_download``)."""
    return rec.status == SKIPPED_FILE_STATUS or bool(getattr(rec, "skip", False))


def _entry_is_skipped(entry: object) -> bool:
    """``_is_skipped`` for a raw state.json file entry."""
    return isinstance(entry, dict) and (
        entry.get("status") == SKIPPED_FILE_STATUS or bool(entry.get("skip"))
    )


def _snapshot(rec: RecordingFile) -> dict:
    """The file's entry as it is now, which later changes to *rec* don't reach."""
    return {**rec.to_dict(), "metadata": dict(rec.metadata or {})}


def skipped_file_names(
    directory_path: str, storage_path: str | None = None
) -> set[str]:
    """Lower-cased names of the group's skipped files.

    Whatever builds the game video from the files on disk leaves these out: a
    skipped file is out of the game even when bytes of it are there (a
    download that stopped short leaves its partial file behind).
    """
    return {
        os.path.basename(f.file_path).lower()
        for f in DirectoryState(directory_path, storage_path).files.values()
        if _is_skipped(f)
    }


# The availability record of a group whose latest upload YouTube hasn't been asked
# about yet (see DirectoryState.record_uploaded_video). Due at once.
UNCHECKED_AVAILABILITY = {"outcome": "unchecked", "next_check": 0, "videos": {}}
#: Everything recorded about the uploaded full-field video (receipts first).
_FULL_FIELD_FIELDS = (
    "uploaded_videos",
    "youtube_availability",
    "full_field_published",
    "full_field_replaced",
    "upload_step_waits",
)


class DirectoryState:
    """Represents the state of files in a directory with state tracking.

    The `storage_path` argument was introduced recently to support relative path
    resolution utilities. Unfortunately, many existing call-sites across the
    code-base (including unit-tests) still instantiate `DirectoryState` with a
    single argument.  In order to maintain backward compatibility while the
    migration is completed we make `storage_path` optional – when it is not
    provided we derive it from the parent folder of `directory_path`.
    """

    def __init__(
        self,
        directory_path: str,
        storage_path: str | None = None,
        *,
        strict: bool = False,
    ):
        # Derive storage_path from directory_path if it was omitted.
        if storage_path is None:
            storage_path = os.path.dirname(os.path.abspath(directory_path))

        self.directory_path = directory_path
        self.storage_path = storage_path
        self.state_file_path = get_state_file_path(directory_path, storage_path)
        self.files: dict[str, RecordingFile] = {}
        # Each file's entry, and the group's status and error, as last read or
        # written here: what differs from them was changed here (_merge_from_disk).
        # A field set on purpose is taken out, so it counts as changed even when
        # it is set to the value it had.
        self._files_on_load: dict[str, dict] = {}
        self._group_on_load: dict = {"status": "pending", "error_message": None}
        self._lock = asyncio.Lock()
        self.status: str = "pending"
        self.error_message: str | None = None
        self.ttt_recording_id: str | None = None
        self.ttt_recording_scope: dict[str, str] | None = None
        self.ttt_publication_game_id: str | None = None
        self.ttt_shared_game: dict | None = None
        self.ttt_game_review_required = False
        # Shared routing decided (or is deciding) this group's destination.
        self.ttt_shared_routing = False
        # The folder of the recording this game was split off from.
        self.part_of: str | None = None

        # Validate directory name format before proceeding
        dir_name = os.path.basename(directory_path)
        try:
            datetime.strptime(dir_name, "%Y.%m.%d-%H.%M.%S")
        except ValueError:
            # Not a video group directory, return early
            return

        self._load_state(strict=strict)

    def _load_state(self, *, strict: bool = False) -> dict:
        """Load the state from the JSON file.

        Returns the parsed JSON dict (empty dict if no state file exists).
        Callers like ClipDiscoveryProcessor read the raw dict to drive
        decisions on .status / .files without mutating self.
        """
        state_data: dict = {}
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    logger.debug(f"Loading directory state from {self.state_file_path}")
                    with open(self.state_file_path) as f:
                        state_data = json.load(f)
                        self.status = state_data.get("status", "pending")
                        self.error_message = state_data.get("error_message")
                        self.ttt_recording_id = state_data.get("ttt_recording_id")
                        self.ttt_recording_scope = state_data.get("ttt_recording_scope")
                        self.ttt_publication_game_id = state_data.get(
                            "ttt_publication_game_id"
                        )
                        self.ttt_shared_game = state_data.get("ttt_shared_game")
                        self.ttt_game_review_required = state_data.get(
                            "ttt_game_review_required", False
                        )
                        self.ttt_shared_routing = bool(
                            state_data.get("ttt_shared_routing")
                        )
                        self.part_of = state_data.get("part_of")

                        self._remember_group()

                        loaded_files = state_data.get("files", {})
                        for file_path, file_data in loaded_files.items():
                            # Ensure backward compatibility with older state files
                            file_data.setdefault("total_size", 0)

                            self.files[file_path] = RecordingFile.from_dict(file_data)
                            self.files[
                                file_path
                            ].file_path = file_path  # Ensure file_path is set
                            self._files_on_load[file_path] = _snapshot(
                                self.files[file_path]
                            )

                    logger.debug(f"Loaded {len(self.files)} files from directory state")
                else:
                    logger.debug(
                        f"No existing state file found at {self.state_file_path}"
                    )
        except (json.JSONDecodeError, KeyError) as e:
            if strict:
                raise
            logger.error(f"Error loading directory state: {e}")
            self.files = {}
            self.status = "pending"
        except TimeoutError as e:
            if strict:
                raise
            logger.error(f"Timeout loading state for {self.directory_path}: {e}")
        except Exception as e:
            if strict:
                raise
            logger.error(f"Could not load state for {self.directory_path}: {e}")
        return state_data

    @property
    def camera_names(self) -> set[str]:
        return {
            name
            for file in self.files.values()
            if isinstance(file.metadata, dict)
            and isinstance(name := file.metadata.get("camera_name"), str)
            and name
        }

    def _save_state_nolock(self):
        """Saves the current state to the JSON file without acquiring the lock.

        Reads existing state.json first so out-of-band fields written by
        sibling helpers (set_youtube_playlist_name, set_autocam_run, ...)
        survive a status update. Without this read-merge, calling
        update_group_status after set_autocam_run would wipe the
        autocam_run marker — which would defeat the resume-after-crash
        path during normal operation.
        """
        try:
            with FileLock(self.state_file_path):
                # Read under the same lock as the write, so nothing written in
                # between (skip_download, a sibling helper) is lost.
                state_data: dict = {}
                if os.path.exists(self.state_file_path):
                    try:
                        with open(self.state_file_path) as f:
                            state_data = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        state_data = {}
                self._merge_from_disk(state_data)
                state_data["status"] = self.status
                state_data["error_message"] = self.error_message
                state_data["files"] = {
                    fp: fs.to_dict() for fp, fs in self.files.items()
                }
                if self.ttt_recording_id is not None:
                    state_data.setdefault("ttt_recording_id", self.ttt_recording_id)
                # Atomic write: temp file then rename to prevent corruption on crash
                temp_path = self.state_file_path + ".tmp"
                with open(temp_path, "w") as f:
                    json.dump(state_data, f, indent=4)
                replace_file(temp_path, self.state_file_path)
                self._files_on_load = {
                    fp: _snapshot(fs) for fp, fs in self.files.items()
                }
                self._remember_group()
        except TimeoutError as e:
            logger.error(f"Timeout saving state for {self.directory_path}: {e}")
        except Exception as e:
            logger.error(f"Could not save state for {self.directory_path}: {e}")
        logger.debug(
            f"Saved directory state with {len(self.files)} files to {self.state_file_path}"
        )

    def _remember_group(self) -> None:
        self._group_on_load = {
            "status": self.status,
            "error_message": self.error_message,
        }

    def _merge_from_disk(self, state_data: dict) -> None:
        """Take over everything on disk that this copy did not change itself.

        This object is a snapshot from whenever it was loaded, and every save
        writes the whole file list, the group's status and its error back. The
        download processor holds one for the length of a download. Files the
        poller added in the meantime were erased by its next save, so the next
        poll took them for new ones: on 2027-01-01 one recording's 305 files
        were reported to Team Tech Tools 6,145 times. A group status set in the
        meantime (a restart from the dashboard, say) was put back the same way.
        """
        if not state_data:
            return  # no state file yet, or an unreadable one
        disk_group = {
            "status": state_data.get("status", "pending"),
            "error_message": state_data.get("error_message"),
        }
        for field, value in self._group_on_load.items():
            if getattr(self, field) == value:
                setattr(self, field, disk_group[field])
                self._group_on_load[field] = disk_group[field]

        disk_files = state_data.get("files")
        for fp, entry in (disk_files if isinstance(disk_files, dict) else {}).items():
            if not isinstance(entry, dict):
                continue
            try:
                self.files[fp] = self._merged_file(fp, entry)
            except (KeyError, TypeError, ValueError) as e:
                logger.error(
                    "Unreadable entry %s in %s: %s", fp, self.state_file_path, e
                )

        # The skipped status is derived: it holds exactly while every file is
        # skipped. A file still wanted reopens the group at once, in this same
        # write: the poller advances its watermark in the same poll, and a
        # settled group would let it pass the file before it downloads.
        if self.status == SKIPPED_GROUP_STATUS:
            if self.files and not self.all_files_skipped():
                self.status = "pending"
        elif (
            disk_group["status"] == SKIPPED_GROUP_STATUS
            and self.status not in SETTLED_GROUP_STATUSES
            and self.all_files_skipped()
        ):
            self.status = SKIPPED_GROUP_STATUS

    def _merged_file(self, file_path: str, entry: dict) -> RecordingFile:
        """One file as it should be saved: the disk's entry with the fields
        changed here put over it.

        A person's skip on disk wins even over a change made here. Nothing in
        the pipeline un-skips a file, so it is always the newer truth; losing
        it would put the file back to ``download_failed``, holding the
        watermark again, ten minutes after the person clicked Skip.
        """
        on_disk = RecordingFile.from_dict({**entry, "file_path": file_path})
        theirs = _snapshot(on_disk)
        mine = self.files.get(file_path)
        loaded = self._files_on_load.get(file_path)
        changed: dict = {}
        if (
            mine is not None
            and loaded is not None  # else another copy found it; it may be further on
            and (on_disk.status != SKIPPED_FILE_STATUS or mine.status == on_disk.status)
        ):
            if theirs == loaded:
                return mine
            changed = {
                key: value
                for key, value in mine.to_dict().items()
                if key not in loaded or value != loaded[key]
            }
        # Noted now, not after the write: if the write fails, what was taken
        # over here must not count as changed here in the next save.
        self._files_on_load[file_path] = {
            key: value for key, value in theirs.items() if key not in changed
        }
        return RecordingFile.from_dict({**on_disk.to_dict(), **changed})

    async def save_state(self):
        """Asynchronously saves the current state to the JSON file."""
        async with self._lock:
            self._save_state_nolock()

    async def add_file(self, file_path, file_obj: RecordingFile):
        """Adds or updates a file in the directory state."""
        async with self._lock:
            if file_path not in self.files:
                if isinstance(file_obj, RecordingFile):
                    file_obj.group_dir = self.directory_path

                self.files[file_path] = file_obj
                self._save_state_nolock()

    async def update_file_state(self, file_path: str, **kwargs) -> None:
        """Update the state of a file in the plan."""
        async with self._lock:
            if file_path not in self.files:
                logger.warning(
                    f"File {os.path.basename(file_path)} not found in directory state"
                )
                return

            loaded = self._files_on_load.setdefault(file_path, {})
            for key, value in kwargs.items():
                setattr(self.files[file_path], key, value)
                loaded.pop(key, None)

            # Update last_updated if the file object has this attribute
            file_obj = self.files[file_path]
            if hasattr(file_obj, "last_updated"):
                file_obj.last_updated = datetime.now()

            self._save_state_nolock()
            logger.debug(f"Updated state for {os.path.basename(file_path)}")

    def get_file_by_path(self, file_path: str) -> RecordingFile | None:
        """Get a file by its full path."""
        return self.files.get(file_path)

    def get_last_file(self) -> RecordingFile | None:
        """Returns the last file in the group based on end time."""
        if not self.files:
            return None
        return max(self.files.values(), key=lambda f: f.end_time)

    def get_first_file(self) -> RecordingFile | None:
        """The first file in the group by start time, leaving out skipped ones.

        It is the game's video time 0, and a skipped file is not in the
        combined video. If every file was skipped, the first of them, so
        callers that only read the camera's name from it still get one.
        """
        if not self.files:
            return None
        kept = [f for f in self.files.values() if not _is_skipped(f)]
        return min(kept or self.files.values(), key=lambda f: f.start_time)

    def get_files_by_status(self, status: str) -> list[RecordingFile]:
        """Returns a list of files matching the given status."""
        return [f for f in self.files.values() if f.status == status]

    def is_last_file(self, file_path: str) -> bool:
        """Check if this is the last file in the group to be processed."""
        # If this is the only file, it's the last file
        if len(self.files) == 1:
            return True

        # If there are any files not yet converted, this is not the last file
        for path, file_obj in self.files.items():
            if (
                path != file_path
                and hasattr(file_obj, "status")
                and file_obj.status not in ["converted", "skipped"]
            ):
                return False

        return True

    def is_file_in_state(self, file_path: str) -> bool:
        """Check if a file is already in the directory state."""
        return file_path in self.files

    # A file within this fraction of the camera-reported size counts as
    # complete. The HTTP fast path is byte-identical to the camera file; the
    # Baichuan path remuxes, shifting the size slightly — 1% absorbs that while
    # still catching truncated downloads (a partial first segment is far smaller
    # than its real ~780MB).
    _SIZE_TOLERANCE = 0.01

    def expected_size(self, file_obj: RecordingFile) -> int | None:
        """Camera-reported recorded size for a file, if known (Search metadata)."""
        try:
            size = (file_obj.metadata or {}).get("size")
            return int(size) if size else None
        except (TypeError, ValueError):
            return None

    def is_file_fully_downloaded(self, file_obj: RecordingFile) -> bool:
        """A file is fully downloaded only if its status is 'downloaded' AND the
        bytes on disk match the camera-reported size (within tolerance).

        ``download_file`` can report success after a short read (it received all
        the bytes the server offered — e.g. the boot-time first-segment race
        serves a truncated file), so status alone is not proof of a complete
        file. If the camera never reported a size, fall back to trusting status.
        """
        if file_obj.status != "downloaded":
            return False
        expected = self.expected_size(file_obj)
        if not expected:
            return True
        try:
            actual = os.path.getsize(file_obj.file_path)
        except OSError:
            return False
        return actual > 0 and abs(actual - expected) / expected < self._SIZE_TOLERANCE

    def get_incomplete_downloads(self) -> list[RecordingFile]:
        """Non-skipped files marked 'downloaded' whose on-disk size does not match
        the camera-reported size — truncated/partial, must be re-downloaded."""
        return [
            f
            for f in self.files.values()
            if not f.skip
            and f.status == "downloaded"
            and not self.is_file_fully_downloaded(f)
        ]

    def all_files_skipped(self) -> bool:
        """The group has files and a person skipped every one of them."""
        return bool(self.files) and all(_is_skipped(f) for f in self.files.values())

    def is_ready_for_combining(self) -> bool:
        """Check if all non-skipped files are downloaded and ready for combining."""
        if not self.files:
            return False

        # Filter out any files that are marked to be skipped.
        files_to_consider = [f for f in self.files.values() if not f.skip]

        # If there are no files left to consider (e.g., all were skipped), we can't combine.
        if not files_to_consider:
            return False

        # Every remaining file must be FULLY downloaded — status 'downloaded'
        # AND its bytes on disk match the camera-reported size. A truncated
        # file must never reach the combine step.
        return all(self.is_file_fully_downloaded(f) for f in files_to_consider)

    async def mark_file_as_skipped(self, file_path: str) -> None:
        """Marks a file to be skipped in future processing, without changing its status."""
        async with self._lock:
            if file_path in self.files:
                self.files[file_path].skip = True
                self._files_on_load.setdefault(file_path, {}).pop("skip", None)
                self._save_state_nolock()

    async def update_group_status(self, status: str, error_message: str | None = None):
        """Update the status of all files in the group."""
        async with self._lock:
            self.status = status
            self.error_message = error_message
            self._group_on_load = {}
            self._save_state_nolock()

    def set_youtube_playlist_name(self, playlist_name: str):
        """Set the YouTube playlist name in the state."""
        try:
            with FileLock(self.state_file_path):
                # Read current state under lock
                state_data = {"files": {}, "status": "pending", "error_message": None}
                if os.path.exists(self.state_file_path):
                    try:
                        with open(self.state_file_path) as f:
                            state_data = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        pass

                state_data["youtube_playlist_name"] = playlist_name

                # Ensure directory exists
                os.makedirs(os.path.dirname(self.state_file_path), exist_ok=True)

                # Atomic write
                temp_path = self.state_file_path + ".tmp"
                with open(temp_path, "w") as f:
                    json.dump(state_data, f, indent=4)
                replace_file(temp_path, self.state_file_path)
        except TimeoutError as e:
            logger.error(
                f"Timeout setting playlist name for {self.directory_path}: {e}"
            )
        logger.debug(
            f"Set youtube_playlist_name to '{playlist_name}' in {self.state_file_path}"
        )

    def set_video_loss(self, lost_seconds: float, detail: str) -> None:
        """Durably flag that combine dropped an undecodable region from this game.

        Byte-complete-but-corrupt camera segments are unrecoverable (re-download
        returns identical bytes), so combine cuts the dead span and the game
        still ships — but it must NOT be shipped as if perfect. This persists a
        ``video_loss`` marker on state.json (total seconds lost + a per-segment
        detail string) so the dashboard, state auditor, and the camera manager
        can see the game lost footage to a camera recording error. It's a flag,
        not a status change: the trim/upload flow continues normally.
        """
        try:
            with FileLock(self.state_file_path):
                state_data = {"files": {}, "status": "pending", "error_message": None}
                if os.path.exists(self.state_file_path):
                    try:
                        with open(self.state_file_path) as f:
                            state_data = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        pass

                state_data["video_loss"] = {
                    "lost_seconds": round(lost_seconds, 1),
                    "detail": detail,
                }

                os.makedirs(os.path.dirname(self.state_file_path), exist_ok=True)
                temp_path = self.state_file_path + ".tmp"
                with open(temp_path, "w") as f:
                    json.dump(state_data, f, indent=4)
                replace_file(temp_path, self.state_file_path)
        except TimeoutError as e:
            logger.error(f"Timeout setting video_loss for {self.directory_path}: {e}")
        logger.warning(
            "Flagged %.1fs of video loss in %s (%s)",
            lost_seconds,
            self.state_file_path,
            detail,
        )

    def get_video_loss(self) -> dict | None:
        """Return the ``video_loss`` marker (lost_seconds + detail) if any."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    try:
                        with open(self.state_file_path) as f:
                            return json.load(f).get("video_loss")
                    except (json.JSONDecodeError, FileNotFoundError):
                        return None
        except TimeoutError as e:
            logger.error(f"Timeout reading video_loss for {self.directory_path}: {e}")
        return None

    async def set_ttt_recording_id(
        self, recording_id: str, *, scope: dict[str, str] | None = None
    ) -> None:
        """Keep the first registered ID within the destination and camera that issued it."""

        def bind(data: dict) -> str:
            if (
                data.get("ttt_publication_game_id") is not None
                and data.get("ttt_recording_scope") != scope
            ):
                raise ValueError(
                    "A scheduled publication has already pinned this recording"
                )
            if (
                data.get("ttt_recording_id")
                and data.get("ttt_recording_scope") == scope
            ):
                return data["ttt_recording_id"]
            data["ttt_recording_id"] = recording_id
            data["ttt_recording_scope"] = scope
            return recording_id

        async with self._lock:
            stored = self._update_state("ttt_recording_id", bind)
            if isinstance(stored, str):
                self.ttt_recording_id = stored
                self.ttt_recording_scope = scope
        logger.debug(
            "Set ttt_recording_id to '%s' in %s", recording_id, self.state_file_path
        )

    def ttt_registered_files(self) -> set[str] | None:
        """Names of the files TTT has accepted for this group's recording, or
        None for a group registered before this was recorded (2026-12-04)."""
        value = self._load_state().get("ttt_registered_files")
        return set(value) if isinstance(value, list) else None

    def mark_ttt_registered(self, names: list[str]) -> None:
        """Add *names* to the files TTT has accepted (see ttt_registered_files)."""

        def add(data: dict) -> None:
            known = data.get("ttt_registered_files")
            known = known if isinstance(known, list) else []
            data["ttt_registered_files"] = sorted(set(known) | set(names))

        self._update_state("ttt_registered_files", add, strict=True)

    def mark_shared_routing(self) -> None:
        """Record that shared routing decides this group's destination."""

        def mark(data: dict) -> None:
            data["ttt_shared_routing"] = True

        self._update_state("ttt_shared_routing", mark, strict=True)
        self.ttt_shared_routing = True

    def choose_shared_game(
        self, game: dict | None, *, reviewed: bool = False
    ) -> dict | None:
        """Persist the first choice or require a manager to resolve an overlap."""

        def choose(data: dict) -> dict | None:
            existing = data.get("ttt_shared_game")
            if existing:
                return existing
            if data.get("status") != "combined":
                return None
            if game is None:
                data["ttt_game_review_required"] = True
                return None
            if data.get("ttt_game_review_required") and not reviewed:
                return None
            data["ttt_shared_game"] = game
            return game

        result = self._update_state("ttt_shared_game", choose, strict=True)
        return result if isinstance(result, dict) else None

    async def pin_ttt_publication(self, game_id: str) -> None:
        """Persist the first verified game with the existing recording binding."""

        def pin(data: dict) -> None:
            if (
                not self.ttt_recording_id
                or not self.ttt_recording_scope
                or data.get("ttt_recording_id") != self.ttt_recording_id
                or data.get("ttt_recording_scope") != self.ttt_recording_scope
            ):
                raise ValueError("The registered recording changed before upload")
            if data.setdefault("ttt_publication_game_id", game_id) != game_id:
                raise ValueError("The recording already has a different scheduled game")

        async with self._lock:
            self._update_state("ttt_publication_game_id", pin, strict=True)
            self.ttt_publication_game_id = game_id

    def get_youtube_playlist_name(self) -> str | None:
        """Get the YouTube playlist name from the state."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path) as f:
                        state_data = json.load(f)
                    return state_data.get("youtube_playlist_name")
        except (json.JSONDecodeError, FileNotFoundError, TimeoutError):
            pass
        return None

    # ------------------------------------------------------------------
    # AutoCam run tracking
    # ------------------------------------------------------------------
    # The tray's _execute_autocam_gui_automation can take 1-2 hours per
    # game. If the tray dies mid-run, the AutoCam process keeps writing
    # to disk; on tray restart we want to reattach to the running window
    # rather than throw away progress and relaunch from frame 0. These
    # helpers persist the launch's PIDs + paths to state.json so the
    # resume path can validate (a) the processes are still alive,
    # (b) the input_path matches the current task, before reattaching.
    #
    # Sync (not async) because the caller runs inside a thread executor
    # via loop.run_in_executor — the same shape as set_youtube_playlist_name.

    def set_autocam_run(self, run_data: dict) -> None:
        """Persist an active AutoCam run marker to state.json.

        Args:
            run_data: Dict with launcher_pid, gui_pids (list), input_path,
                output_path, started_at (ISO8601). Stored verbatim under
                the "autocam_run" key.
        """
        self._update_state_field("autocam_run", run_data)

    def clear_autocam_run(self) -> None:
        """Remove the autocam_run marker (run finished successfully or failed)."""
        self._update_state_field("autocam_run", None)

    def get_uploaded_videos(self, *, strict: bool = False) -> dict:
        """Map of ``kind`` -> YouTube video id already uploaded for this group.

        Kinds are ``"processed"`` and ``"raw"``. Absent key means not yet
        uploaded. Used to make YoutubeUploadTask resumable per file: the
        task uploads both videos and only marks the group complete when
        BOTH succeed, so any failure of the second one re-ran the first
        on the next attempt. That cost a duplicate video on YouTube and
        1,600 quota units -- a sixth of the daily allowance, which is
        only six uploads/day (2026-08-03: 07.06's processed video went
        up twice, and the wasted unit is what pushed the last raw upload
        past the quota).
        """
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path) as f:
                        state_data = json.load(f)
                    value = state_data.get("uploaded_videos")
                    if isinstance(value, dict):
                        return value
        except FileNotFoundError:
            pass
        except (json.JSONDecodeError, TimeoutError):
            if strict:
                raise
        return {}

    def record_uploaded_video(
        self,
        kind: str,
        video_id: str,
        playback_spans: list[CameraSpan] | None = None,
        *,
        on_write: Callable[[dict], bool] | None = None,
    ) -> None:
        """Remember that *kind* is already on YouTube as *video_id*.

        In the same write, a group with no availability record is marked
        "unchecked": YouTube hasn't been asked whether this upload plays, so a
        restart before that check must not restore the group as published.
        *on_write* records anything else that must land in that same write; it
        runs first, and when it returns False the upload is not recorded (it
        was made for an attempt that has since been replaced).
        """

        def assign(state_data: dict) -> None:
            if on_write is not None and not on_write(state_data):
                return
            for field, updates in (
                ("uploaded_videos", {kind: video_id}),
                (
                    "uploaded_video_timelines",
                    {video_id: playback_spans} if playback_spans else None,
                ),
            ):
                if updates is None:
                    continue
                existing = state_data.get(field)
                state_data[field] = {
                    **(existing if isinstance(existing, dict) else {}),
                    **updates,
                }
            if not isinstance(state_data.get("youtube_availability"), dict):
                state_data["youtube_availability"] = {
                    **UNCHECKED_AVAILABILITY,
                    "videos": {},
                }

        self._update_state("uploaded_videos", assign, strict=True)

    def get_uploaded_video_timelines(
        self, *, strict: bool = False
    ) -> dict[str, list[CameraSpan]]:
        """Return timing snapshots for already published YouTube IDs."""
        try:
            with FileLock(self.state_file_path), open(self.state_file_path) as f:
                value = json.load(f).get("uploaded_video_timelines")
                if isinstance(value, dict):
                    return value
        except FileNotFoundError:
            pass
        except (TimeoutError, ValueError):
            if strict:
                raise
        return {}

    def get_youtube_availability(self) -> dict | None:
        """What the last YouTube availability check found for this group's
        uploaded videos, or None when nothing is pending (see
        YoutubeUploadTask)."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path) as f:
                        value = json.load(f).get("youtube_availability")
                    if isinstance(value, dict):
                        return value
        except (json.JSONDecodeError, FileNotFoundError, TimeoutError):
            pass
        return None

    def forget_uploaded_videos(self, kinds: list[str]) -> None:
        """Drop the upload receipts for *kinds* (YouTube no longer has those
        videos) and the availability record, so the next run uploads them
        again."""

        def drop(state_data: dict) -> None:
            uploaded = state_data.get("uploaded_videos")
            if isinstance(uploaded, dict):
                for kind in kinds:
                    uploaded.pop(kind, None)
            state_data["youtube_availability"] = None

        self._update_state("uploaded_videos", drop, strict=True)

    def forget_replaced_full_field(self, *, keep_beside_tracked: bool) -> dict | None:
        """The full-field file is being replaced: drop its upload receipt and
        everything recorded about that upload, so the new file uploads. Kept
        with *keep_beside_tracked* when the tracked video is uploaded too.
        Returns the dropped fields for :meth:`restore_full_field`, or None when
        nothing was dropped."""

        def drop(state_data: dict) -> dict | None:
            uploaded = state_data.get("uploaded_videos")
            if not isinstance(uploaded, dict) or not uploaded.get("raw"):
                return None
            if keep_beside_tracked and uploaded.get("processed"):
                return None
            before = {
                key: copy.deepcopy(state_data.get(key)) for key in _FULL_FIELD_FIELDS
            }
            for key in _FULL_FIELD_FIELDS[1:]:
                state_data.pop(key, None)
            state_data["full_field_replaced"] = uploaded.pop("raw")
            return before

        result = self._update_state("uploaded_videos", drop, strict=True)
        return result if isinstance(result, dict) else None

    def restore_full_field(self, fields: dict) -> None:
        """Put back what :meth:`forget_replaced_full_field` dropped."""

        def put_back(state_data: dict) -> None:
            for key, value in fields.items():
                if value is None:
                    state_data.pop(key, None)
                else:
                    state_data[key] = value

        self._update_state("uploaded_videos", put_back, strict=True)

    def get_replaced_full_field(self) -> str | None:
        """The last uploaded full-field video whose file was replaced since."""
        return self._load_state().get("full_field_replaced")

    def set_upload_step_waits(self, video_id: str | None) -> None:
        """Record that the upload step was reported unfinished because the
        tracked video was to follow full-field video *video_id* (None: it has
        been reported finished)."""
        self._update_state_field("upload_step_waits", video_id)

    def set_youtube_availability(self, value: dict | None) -> None:
        """Store (or with None, clear) the YouTube availability record."""
        self._update_state_field("youtube_availability", value)

    def save_youtube_check(
        self, seen: dict | None, record: dict
    ) -> tuple[bool, str | None]:
        """Store an availability check's *record*, in one locked write, only if
        the record on disk is still *seen* (what the check read before it).
        Returns whether it was stored, and the group's status as it is now.
        Not stored when another writer changed the record meanwhile (a restart
        from Upload marking it due now and not reported): the check must not
        put its schedule back over that."""

        def assign(state_data: dict) -> tuple[bool, str | None]:
            current = state_data.get("youtube_availability")
            if (current if isinstance(current, dict) else None) != seen:
                return False, state_data.get("status")
            state_data["youtube_availability"] = record
            return True, state_data.get("status")

        result = self._update_state("youtube_availability", assign, strict=True)
        return result if isinstance(result, tuple) else (False, None)

    def note_youtube_reported(self, checked_at: float, delivered: bool) -> None:
        """Record whether the result of the availability check made at
        *checked_at* reached the recording's destination. A re-check that finds
        the same result again stays quiet only once it has; a later check's
        record, or one a restart from Upload marked due now, is left alone."""

        def assign(state_data: dict) -> None:
            record = state_data.get("youtube_availability")
            if (
                isinstance(record, dict)
                and record.get("checked_at") == checked_at
                and record.get("next_check") != 0
            ):
                record["reported"] = delivered

        self._update_state("youtube_availability", assign)

    def recheck_youtube_now(self) -> None:
        """A restart from Upload: YouTube is asked again at the next pass, not
        when the scheduled re-check is due, and that pass reports its result
        even if nothing changed."""

        def assign(state_data: dict) -> None:
            record = state_data.get("youtube_availability")
            if isinstance(record, dict):
                record["next_check"] = 0
                record["reported"] = False

        self._update_state("youtube_availability", assign)

    def mark_youtube_unchecked(self) -> None:
        """Give a group with no availability record an "unchecked" one, due now
        (see record_uploaded_video)."""

        def assign(state_data: dict) -> None:
            if not isinstance(state_data.get("youtube_availability"), dict):
                state_data["youtube_availability"] = {
                    **UNCHECKED_AVAILABILITY,
                    "videos": {},
                }

        self._update_state("youtube_availability", assign, strict=True)

    def mark_youtube_playable(self, video_ids: list[str]) -> None:
        """Record, in one write, that YouTube said these videos play: clears the
        availability record and remembers the ids as checked."""

        def assign(state_data: dict) -> None:
            state_data.pop("youtube_availability", None)
            known = state_data.get("youtube_playable_ids")
            state_data["youtube_playable_ids"] = sorted(
                {*(known if isinstance(known, list) else []), *video_ids}
            )

        self._update_state("youtube_playable_ids", assign, strict=True)

    def replace_status(
        self, expected: str | None, status: str, message: str | None = None
    ) -> bool:
        """Set the status (and error_message) only if the status on disk is
        still *expected*, in one locked write. False when another writer (a
        retry started from the dashboard) changed it meanwhile."""

        def assign(state_data: dict) -> bool:
            if state_data.get("status") != expected:
                return False
            state_data["status"] = status
            state_data["error_message"] = message
            return True

        changed = bool(self._update_state("status", assign))
        if changed:
            self.status, self.error_message = status, message
            self._remember_group()
        return changed

    def set_error_message(self, message: str | None) -> None:
        """Set (or with None, clear) error_message without touching the
        status: a writer that read the status earlier must not put it back
        over one changed since (a retry finishing during an upload)."""

        def assign(state_data: dict) -> None:
            state_data["error_message"] = message

        self._update_state("error_message", assign)
        self.error_message = message
        self._group_on_load["error_message"] = message

    def mark_full_field_published(self, video_id: str) -> None:
        """Record that the full-field video *video_id* was published on its
        own (processing had not finished), so recovery stops queuing it."""
        self._update_state_field("full_field_published", video_id, strict=True)

    def get_full_field_published(self) -> str | None:
        """The full-field video id published on its own, or None."""
        value = self._load_state().get("full_field_published")
        return value if isinstance(value, str) else None

    def get_youtube_playable_ids(self) -> set[str]:
        """Video ids YouTube has said play (see mark_youtube_playable)."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path) as f:
                        value = json.load(f).get("youtube_playable_ids")
                    if isinstance(value, list):
                        return {str(v) for v in value}
        except (json.JSONDecodeError, FileNotFoundError, TimeoutError):
            pass
        return set()

    def get_autocam_run(self) -> dict | None:
        """Read the autocam_run marker, or None if no run is recorded."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path) as f:
                        state_data = json.load(f)
                    return state_data.get("autocam_run")
        except (json.JSONDecodeError, FileNotFoundError, TimeoutError):
            pass
        return None

    # ------------------------------------------------------------------
    # Game-phase boundaries (kickoff / halftime / second-half / end)
    # ------------------------------------------------------------------
    # The phase_detect pipeline step persists the fused boundaries here so the
    # later TTT push (S2) and the dashboard can read them. Stored verbatim under
    # "game_phases" (source "phase_fused" + the four offsets + the sanity-gate
    # verdict). Sync helpers via _update_state_field, like set_autocam_run.

    def set_game_phases(self, phases: dict) -> None:
        """Persist the fused game-phase boundaries to state.json.

        Args:
            phases: Dict with at least ``source``, ``ok`` and a ``times`` map
                (kickoff / halftime / second_half / end offsets). Stored
                verbatim under the ``game_phases`` key.
        """
        self._update_state_field("game_phases", phases)

    def get_game_phases(self) -> dict | None:
        """Read the ``game_phases`` marker, or None if none is recorded."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path) as f:
                        state_data = json.load(f)
                    return state_data.get("game_phases")
        except (json.JSONDecodeError, FileNotFoundError, TimeoutError):
            pass
        return None

    def _update_state_field(
        self,
        key: str,
        value,
        *,
        merge: bool = False,
        other_maps: dict | None = None,
        strict: bool = False,
    ) -> None:
        """Read-modify-write a single state.json field under FileLock.

        Setting *value* to ``None`` deletes the key. Atomic via temp file
        + os.replace so a crash mid-write can't corrupt state.json.
        """

        def assign(state_data: dict) -> None:
            if value is None:
                state_data.pop(key, None)
            elif merge:
                patches = {key: value, **(other_maps or {})}
                for field, updates in patches.items():
                    existing = state_data.get(field)
                    state_data[field] = {
                        **(existing if isinstance(existing, dict) else {}),
                        **updates,
                    }
            else:
                state_data[key] = value

        self._update_state(key, assign, strict=strict)

    def _update_state(
        self, key: str, update: Callable[[dict], object], *, strict: bool = False
    ) -> object | None:
        try:
            with FileLock(self.state_file_path):
                state_data = {"files": {}, "status": "pending", "error_message": None}
                if os.path.exists(self.state_file_path):
                    try:
                        with open(self.state_file_path) as f:
                            state_data = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        if strict:
                            raise
                        pass

                result = update(state_data)

                os.makedirs(os.path.dirname(self.state_file_path), exist_ok=True)
                temp_path = self.state_file_path + ".tmp"
                with open(temp_path, "w") as f:
                    json.dump(state_data, f, indent=4)
                replace_file(temp_path, self.state_file_path)
                return result
        except TimeoutError as e:
            if strict:
                raise
            logger.error("Timeout updating %s for %s: %s", key, self.directory_path, e)
        except Exception as e:
            if strict:
                raise
            logger.error("Could not update %s for %s: %s", key, self.directory_path, e)
        return None


# ----------------------------------------------------------------------
# Giving up on a download, deliberately
# ----------------------------------------------------------------------
# A file the camera keeps listing but that never downloads (corrupt on the SD
# card, say) is left ``download_failed``: the camera has not confirmed it gone,
# so the downloader will not abandon it, and the StateAuditor retries it every
# pass. It holds that camera's watermark -- and the archiving of every later
# game -- until someone decides. These two functions are that decision: one to
# see what is stuck, one to let a file go. The dashboard calls them; the TTT
# command will call the same ones.


class SkipDownloadError(ValueError):
    """``skip_download`` refused: an unknown group or file, or a file there is
    nothing to give up on. The message says which, for a person to read."""


@dataclass(frozen=True)
class SkipResult:
    group: str
    file_name: str
    previous_status: str
    # False when the file was already skipped (a repeat request is a no-op).
    changed: bool


def _base_name(path: str) -> str:
    """Last component of a path written with either separator.

    state.json keys are local paths, and a request can name a file by its
    Windows path or its POSIX one; both must find the same entry.
    """
    return str(path).replace(os.sep, "/").replace("\\", "/").rsplit("/", 1)[-1]


def _resolve_group_dir(storage_path: str, group_dir: str) -> str:
    """Return the real group directory for *group_dir* (a name or a path).

    Refuses anything that is not a recording group directly under
    *storage_path* -- a name the poller would not have made, or a path that
    escapes the storage root.
    """
    raw = str(group_dir or "").strip()
    if not raw:
        raise SkipDownloadError("No recording group given.")
    name = os.path.basename(os.path.normpath(raw))
    try:
        datetime.strptime(name, _GROUP_DIR_FORMAT)
    except ValueError:
        raise SkipDownloadError(
            f"{raw!r} is not a recording group (expected a name like "
            "2026.07.01-10.00.00)."
        ) from None
    candidate = raw if os.path.isabs(raw) else os.path.join(storage_path, raw)
    root = os.path.normcase(os.path.realpath(storage_path))
    parent = os.path.normcase(os.path.dirname(os.path.realpath(candidate)))
    if parent != root:
        raise SkipDownloadError(
            f"{raw!r} is not a recording group in this storage folder."
        )
    if not os.path.isdir(candidate):
        raise SkipDownloadError(f"No recording group {name} in storage.")
    return candidate


def skip_download(
    storage_path: str,
    group_dir: str,
    file_path: str,
    by: str,
    reason: str | None = None,
    *,
    require_failing: bool = False,
    camera: str | None = None,
) -> SkipResult:
    """Give up on one download, because a person said so.

    Marks the file ``skipped`` (and ``skip``), which every part of the
    pipeline treats as settled: the camera poller's watermark passes it, the
    StateAuditor stops re-queuing it, the download processor will not fetch
    it, and the rest of its group may combine without it. Records who, when
    and why on the file entry. Logged at WARNING -- footage is being given up.

    Args:
        storage_path: The storage root holding the group directories.
        group_dir: The group, by directory name (``2026.07.01-10.00.00``) or
            full path. Must sit directly under ``storage_path``.
        file_path: The file, by name or by its full local path.
        by: Who decided, e.g. ``"dashboard"`` or a TTT user. Required.
        reason: Optional note, kept on the file entry.
        require_failing: Refuse a file that has not failed (status
            ``download_failed`` or a failed retry round behind it) -- for a
            request from elsewhere, which may only skip what this install
            listed as stuck. The dashboard lists only such files anyway.
        camera: When given, refuse a file recorded by another camera (a
            remote command names the camera it was sent for).

    Returns:
        A ``SkipResult``; ``changed`` is False if it was already skipped.

    Raises:
        SkipDownloadError: unknown group or file, no ``by``, an unreadable
            state file, or a file that is not a failed download -- one that
            already downloaded (there is nothing to give up on), is
            downloading right now, or sits in a group that is already past
            the download phase.
    """
    who = (by or "").strip()
    if not who:
        raise SkipDownloadError("Say who is skipping this download (by=...).")
    group_path = _resolve_group_dir(storage_path, group_dir)
    group = os.path.basename(os.path.normpath(group_path))
    file_name = _base_name(file_path or "")
    if not file_name:
        raise SkipDownloadError("No file given.")

    state_path = get_state_file_path(group_path, storage_path)
    if not os.path.isfile(state_path):
        raise SkipDownloadError(f"Recording group {group} has no state file.")

    note = (reason or "").strip() or None
    if note is not None and len(note) > MAX_SKIP_REASON_CHARS:
        raise SkipDownloadError(
            f"Keep the reason to {MAX_SKIP_REASON_CHARS} characters "
            f"({len(note)} given)."
        )
    with FileLock(state_path):
        try:
            with open(state_path, encoding="utf-8") as f:
                state_data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise SkipDownloadError(
                f"Could not read the state of {group}: {e}"
            ) from None
        files = state_data.get("files") if isinstance(state_data, dict) else None
        if not isinstance(files, dict):
            files = {}
        key = next((fp for fp in files if _base_name(fp) == file_name), None)
        if key is None or not isinstance(files[key], dict):
            raise SkipDownloadError(f"{file_name} is not a recording in {group}.")
        entry = files[key]
        status = str(entry.get("status") or "pending")

        if status == SKIPPED_FILE_STATUS:
            logger.info(
                "DOWNLOAD: %s/%s is already skipped (by %s at %s); nothing to do.",
                group,
                file_name,
                entry.get("skipped_by"),
                entry.get("skipped_at"),
            )
            return SkipResult(group, file_name, status, changed=False)

        group_status = state_data.get("status")
        if group_status in SETTLED_GROUP_STATUSES:
            raise SkipDownloadError(
                f"{group} is already {group_status}; its files are past "
                "downloading and hold nothing up."
            )
        if status in DOWNLOADED_FILE_STATUSES:
            raise SkipDownloadError(
                f"{file_name} is already {status}. Skip is for downloads that "
                "keep failing; this one succeeded."
            )
        if status == "downloading":
            raise SkipDownloadError(
                f"{file_name} is downloading right now. Skip it if this attempt fails."
            )
        if status not in SKIPPABLE_FILE_STATUSES:
            raise SkipDownloadError(
                f"{file_name} has status {status!r}, which cannot be skipped."
            )
        if require_failing:
            try:
                attempts = int(entry.get("failed_attempts") or 0)
            except (TypeError, ValueError):
                attempts = 0
            if status != "download_failed" and attempts <= 0:
                raise SkipDownloadError(
                    f"{file_name} has not failed; only a download that keeps "
                    "failing can be skipped from elsewhere."
                )
        if camera:
            metadata = entry.get("metadata")
            recorded_by = (
                metadata.get("camera_name") if isinstance(metadata, dict) else None
            )
            if recorded_by and recorded_by != camera:
                raise SkipDownloadError(
                    f"{file_name} was recorded by {recorded_by}, not {camera}."
                )

        now = datetime.now().isoformat()
        entry["status"] = SKIPPED_FILE_STATUS
        entry["skip"] = True
        entry["skipped_at"] = now
        entry["skipped_by"] = who
        entry["skip_reason"] = note
        entry["last_updated"] = now
        # That was the last file still wanted: nothing is left to combine, so
        # settle the group instead of leaving it in the download phase forever.
        settles_group = all(_entry_is_skipped(e) for e in files.values())
        if settles_group:
            state_data["status"] = SKIPPED_GROUP_STATUS

        temp_path = state_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(state_data, f, indent=4)
        replace_file(temp_path, state_path)

    logger.warning(
        "DOWNLOAD: %s/%s SKIPPED by %s (was %s, %s failed round(s)%s). It will "
        "not be downloaded; the camera watermark may now pass it.",
        group,
        file_name,
        who,
        status,
        entry.get("failed_attempts") or 0,
        f"; reason: {note}" if note else "",
    )
    if settles_group:
        logger.warning(
            "DOWNLOAD: every file in %s is now skipped; the group is settled as "
            "%r and will not be combined or uploaded.",
            group,
            SKIPPED_GROUP_STATUS,
        )
    return SkipResult(group, file_name, status, changed=True)


def list_stuck_downloads(storage_path: str) -> list[dict]:
    """Downloads that keep failing and are still holding things up.

    A file is listed when its group is still in the download phase, it is not
    settled (downloaded, skipped, abandoned ...) or flagged ``skip``, and it
    has failed: status ``download_failed``, or a failed retry round behind it
    while it waits in ``pending``. A file mid-download is left out -- it is
    being tried right now, and ``skip_download`` would refuse it.

    Each such file holds its camera's watermark, and with it the archiving of
    every later game. Oldest recording first. Reads ``state.json`` directly
    and passes over any group it cannot read, so one bad file never blanks
    the list.
    """
    stuck: list[dict] = []
    try:
        entries = sorted(os.listdir(storage_path))
    except OSError as e:
        logger.error("Cannot list storage %s for stuck downloads: %s", storage_path, e)
        return stuck

    for name in entries:
        try:
            datetime.strptime(name, _GROUP_DIR_FORMAT)
        except ValueError:
            continue
        state_path = os.path.join(storage_path, name, "state.json")
        if not os.path.isfile(state_path):
            continue
        try:
            with open(state_path, encoding="utf-8") as f:
                state_data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Cannot read %s for stuck downloads: %s", state_path, e)
            continue
        if not isinstance(state_data, dict):
            continue
        if state_data.get("status") in SETTLED_GROUP_STATUSES:
            continue
        files = state_data.get("files")
        if not isinstance(files, dict):
            continue
        for fp, entry in files.items():
            if not isinstance(entry, dict) or entry.get("skip"):
                continue
            status = str(entry.get("status") or "pending")
            if status in SETTLED_FILE_STATUSES or status == "downloading":
                continue
            try:
                attempts = int(entry.get("failed_attempts") or 0)
            except (TypeError, ValueError):
                attempts = 0
            if status != "download_failed" and attempts <= 0:
                continue
            metadata = entry.get("metadata")
            camera = metadata.get("camera_name") if isinstance(metadata, dict) else None
            stuck.append(
                {
                    "group": name,
                    "file_name": _base_name(fp),
                    "camera": camera,
                    "status": status,
                    "start_time": entry.get("start_time"),
                    "end_time": entry.get("end_time"),
                    "failed_attempts": attempts,
                    "last_error": entry.get("error_message"),
                    "last_failed_at": entry.get("last_failed_at"),
                }
            )
    stuck.sort(key=lambda s: (str(s["start_time"] or ""), s["group"], s["file_name"]))
    return stuck
