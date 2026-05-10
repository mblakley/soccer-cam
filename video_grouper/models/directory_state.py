from __future__ import annotations
import asyncio
from typing import Optional
import logging
import json
import os
from datetime import datetime
from ..utils.locking import FileLock
from ..utils.paths import get_state_file_path
from .recording_file import RecordingFile

logger = logging.getLogger(__name__)


class DirectoryState:
    """Represents the state of files in a directory with state tracking.

    The `storage_path` argument was introduced recently to support relative path
    resolution utilities. Unfortunately, many existing call-sites across the
    code-base (including unit-tests) still instantiate `DirectoryState` with a
    single argument.  In order to maintain backward compatibility while the
    migration is completed we make `storage_path` optional – when it is not
    provided we derive it from the parent folder of `directory_path`.
    """

    def __init__(self, directory_path: str, storage_path: str | None = None):
        # Derive storage_path from directory_path if it was omitted.
        if storage_path is None:
            storage_path = os.path.dirname(os.path.abspath(directory_path))

        self.directory_path = directory_path
        self.storage_path = storage_path
        self.state_file_path = get_state_file_path(directory_path, storage_path)
        self.files: dict[str, RecordingFile] = {}
        self._lock = asyncio.Lock()
        self.status: str = "pending"
        self.error_message: Optional[str] = None
        self.ttt_recording_id: Optional[str] = None

        # Validate directory name format before proceeding
        dir_name = os.path.basename(directory_path)
        try:
            datetime.strptime(dir_name, "%Y.%m.%d-%H.%M.%S")
        except ValueError:
            # Not a video group directory, return early
            return

        self._load_state()

    def _load_state(self):
        """Load the state from the JSON file."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    logger.debug(f"Loading directory state from {self.state_file_path}")
                    with open(self.state_file_path, "r") as f:
                        state_data = json.load(f)
                        self.status = state_data.get("status", "pending")
                        self.error_message = state_data.get("error_message")
                        self.ttt_recording_id = state_data.get("ttt_recording_id")

                        loaded_files = state_data.get("files", {})
                        for file_path, file_data in loaded_files.items():
                            # Ensure backward compatibility with older state files
                            file_data.setdefault("total_size", 0)

                            self.files[file_path] = RecordingFile.from_dict(file_data)
                            self.files[
                                file_path
                            ].file_path = file_path  # Ensure file_path is set

                    logger.debug(f"Loaded {len(self.files)} files from directory state")
                else:
                    logger.debug(
                        f"No existing state file found at {self.state_file_path}"
                    )
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Error loading directory state: {e}")
            self.files = {}
            self.status = "pending"
        except TimeoutError as e:
            logger.error(f"Timeout loading state for {self.directory_path}: {e}")
        except Exception as e:
            logger.error(f"Could not load state for {self.directory_path}: {e}")

    def _save_state_nolock(self):
        """Saves the current state to the JSON file without acquiring the lock.

        Reads existing state.json first so out-of-band fields written by
        sibling helpers (set_youtube_playlist_name, set_autocam_run, ...)
        survive a status update. Without this read-merge, calling
        update_group_status after set_autocam_run would wipe the
        autocam_run marker — which would defeat the resume-after-crash
        path during normal operation.
        """
        files_dict = {fp: fs.to_dict() for fp, fs in self.files.items()}
        state_data: dict = {}
        if os.path.exists(self.state_file_path):
            try:
                with open(self.state_file_path, "r") as f:
                    state_data = json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                state_data = {}
        state_data["status"] = self.status
        state_data["error_message"] = self.error_message
        state_data["files"] = files_dict
        if self.ttt_recording_id is not None:
            state_data["ttt_recording_id"] = self.ttt_recording_id
        try:
            with FileLock(self.state_file_path):
                # Atomic write: temp file then rename to prevent corruption on crash
                temp_path = self.state_file_path + ".tmp"
                with open(temp_path, "w") as f:
                    json.dump(state_data, f, indent=4)
                os.replace(temp_path, self.state_file_path)
        except TimeoutError as e:
            logger.error(f"Timeout saving state for {self.directory_path}: {e}")
        except Exception as e:
            logger.error(f"Could not save state for {self.directory_path}: {e}")
        logger.debug(
            f"Saved directory state with {len(self.files)} files to {self.state_file_path}"
        )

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

            for key, value in kwargs.items():
                setattr(self.files[file_path], key, value)

            # Update last_updated if the file object has this attribute
            file_obj = self.files[file_path]
            if hasattr(file_obj, "last_updated"):
                file_obj.last_updated = datetime.now()

            self._save_state_nolock()
            logger.debug(f"Updated state for {os.path.basename(file_path)}")

    def get_file_by_path(self, file_path: str) -> Optional[RecordingFile]:
        """Get a file by its full path."""
        return self.files.get(file_path)

    def get_last_file(self) -> Optional[RecordingFile]:
        """Returns the last file in the group based on end time."""
        if not self.files:
            return None
        return max(self.files.values(), key=lambda f: f.end_time)

    def get_first_file(self) -> Optional[RecordingFile]:
        """Returns the first file in the group based on start time."""
        if not self.files:
            return None
        return min(self.files.values(), key=lambda f: f.start_time)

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

    def is_ready_for_combining(self) -> bool:
        """Check if all non-skipped files are downloaded and ready for combining."""
        if not self.files:
            return False

        # Filter out any files that are marked to be skipped.
        files_to_consider = [f for f in self.files.values() if not f.skip]

        # If there are no files left to consider (e.g., all were skipped), we can't combine.
        if not files_to_consider:
            return False

        # All of the remaining files must be in the 'downloaded' state.
        return all(f.status == "downloaded" for f in files_to_consider)

    async def mark_file_as_skipped(self, file_path: str) -> None:
        """Marks a file to be skipped in future processing, without changing its status."""
        async with self._lock:
            if file_path in self.files:
                self.files[file_path].skip = True
                self._save_state_nolock()

    async def update_group_status(
        self, status: str, error_message: Optional[str] = None
    ):
        """Update the status of all files in the group."""
        async with self._lock:
            self.status = status
            self.error_message = error_message
            self._save_state_nolock()

    def set_youtube_playlist_name(self, playlist_name: str):
        """Set the YouTube playlist name in the state."""
        try:
            with FileLock(self.state_file_path):
                # Read current state under lock
                state_data = {"files": {}, "status": "pending", "error_message": None}
                if os.path.exists(self.state_file_path):
                    try:
                        with open(self.state_file_path, "r") as f:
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
                os.replace(temp_path, self.state_file_path)
        except TimeoutError as e:
            logger.error(
                f"Timeout setting playlist name for {self.directory_path}: {e}"
            )
        logger.debug(
            f"Set youtube_playlist_name to '{playlist_name}' in {self.state_file_path}"
        )

    async def set_ttt_recording_id(self, recording_id: str) -> None:
        """Persist the TTT recording ID for this group to state.json."""
        async with self._lock:
            self.ttt_recording_id = recording_id
            self._save_state_nolock()
        logger.debug(
            "Set ttt_recording_id to '%s' in %s", recording_id, self.state_file_path
        )

    def get_youtube_playlist_name(self) -> Optional[str]:
        """Get the YouTube playlist name from the state."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path, "r") as f:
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

    def get_autocam_run(self) -> Optional[dict]:
        """Read the autocam_run marker, or None if no run is recorded."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path, "r") as f:
                        state_data = json.load(f)
                    return state_data.get("autocam_run")
        except (json.JSONDecodeError, FileNotFoundError, TimeoutError):
            pass
        return None

    # ------------------------------------------------------------------
    # Secondary run tracking
    # ------------------------------------------------------------------
    # The secondary-render feature can produce multiple ancillary passes
    # per game (one per configured (label, model_path) pair). Each pass
    # records its outcome under state.json["secondary_runs"][label] so
    # the discovery processor can dedupe re-enqueues across cycles.

    def set_secondary_run(self, label: str, run_data: dict) -> None:
        """Merge a single secondary-run entry into state.json under FileLock.

        Args:
            label: Label key under ``secondary_runs`` (matches the
                ``SecondaryModelEntry.label`` from config).
            run_data: Dict with ``status`` (``done``/``failed``),
                ``output``, ``model_path``, ``finished_at`` (ISO8601).
        """
        try:
            with FileLock(self.state_file_path):
                state_data: dict = {
                    "files": {},
                    "status": "pending",
                    "error_message": None,
                }
                if os.path.exists(self.state_file_path):
                    try:
                        with open(self.state_file_path, "r") as f:
                            state_data = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        pass

                runs = state_data.get("secondary_runs") or {}
                if not isinstance(runs, dict):
                    runs = {}
                runs[label] = run_data
                state_data["secondary_runs"] = runs

                os.makedirs(os.path.dirname(self.state_file_path), exist_ok=True)
                temp_path = self.state_file_path + ".tmp"
                with open(temp_path, "w") as f:
                    json.dump(state_data, f, indent=4)
                os.replace(temp_path, self.state_file_path)
        except TimeoutError as e:
            logger.error(
                "Timeout updating secondary_runs[%s] for %s: %s",
                label,
                self.directory_path,
                e,
            )
        except Exception as e:
            logger.error(
                "Could not update secondary_runs[%s] for %s: %s",
                label,
                self.directory_path,
                e,
            )

    def get_secondary_runs(self) -> dict:
        """Read all secondary-run entries; empty dict if none recorded."""
        try:
            with FileLock(self.state_file_path):
                if os.path.exists(self.state_file_path):
                    with open(self.state_file_path, "r") as f:
                        state_data = json.load(f)
                    runs = state_data.get("secondary_runs") or {}
                    return runs if isinstance(runs, dict) else {}
        except (json.JSONDecodeError, FileNotFoundError, TimeoutError):
            pass
        return {}

    def _update_state_field(self, key: str, value) -> None:
        """Read-modify-write a single state.json field under FileLock.

        Setting *value* to ``None`` deletes the key. Atomic via temp file
        + os.replace so a crash mid-write can't corrupt state.json.
        """
        try:
            with FileLock(self.state_file_path):
                state_data = {"files": {}, "status": "pending", "error_message": None}
                if os.path.exists(self.state_file_path):
                    try:
                        with open(self.state_file_path, "r") as f:
                            state_data = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        pass

                if value is None:
                    state_data.pop(key, None)
                else:
                    state_data[key] = value

                os.makedirs(os.path.dirname(self.state_file_path), exist_ok=True)
                temp_path = self.state_file_path + ".tmp"
                with open(temp_path, "w") as f:
                    json.dump(state_data, f, indent=4)
                os.replace(temp_path, self.state_file_path)
        except TimeoutError as e:
            logger.error("Timeout updating %s for %s: %s", key, self.directory_path, e)
        except Exception as e:
            logger.error("Could not update %s for %s: %s", key, self.directory_path, e)
