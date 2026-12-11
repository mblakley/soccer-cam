# Architecture & Development Reference

Reference details moved out of `CLAUDE.md` so day-to-day agent context stays lean. See `docs/DEVELOPMENT.md` for setup, test timings, and UI preview details.

## Build & Run Commands

Package manager: `uv` (not `pip`).

```bash
uv sync                                 # lint, format, test deps
uv sync --extra tray --extra service    # optional: PyQt6 tray, pywin32 service (dev = PyInstaller/Cython)
uv run python run.py                    # main application
uv run python -m video_grouper.tray     # Windows tray GUI
uv run python -m video_grouper.service  # Windows service
```

### Testing & Linting

```bash
uv run pytest                                                    # all tests
uv run pytest tests/test_camera_poller.py                        # single file
uv run pytest tests/test_dahua_camera.py::TestDahuaCameraAvailability::test_check_availability_failure -v
uv run pytest -m "not integration and not e2e" -n auto           # unit tests (parallel)
uv run pytest -m "integration"                                   # integration tests only
uv run ruff check --fix && uv run ruff format                    # lint + format (double quotes, Python 3.13)
uv run pre-commit run --all-files
```

- `-n auto` is omitted from `addopts` so single-file runs stay in-process (`-s`, `--pdb` work as usual).
- Test markers: `slow`, `integration`, `e2e`. Tests using wall-clock sleeps are `integration`. Unit tests must shorten timeouts or fake the clock (see `tests/test_autocam_resume.py::_FakeClock`).
- Async tests use `asyncio_mode = "strict"` â€” always decorate async tests with `@pytest.mark.asyncio`.
- Global fixtures in `tests/conftest.py`: `mock_ffmpeg`, `mock_file_system`, `mock_httpx`, `temp_storage`, `mock_config`, `cleanup_asyncio_tasks`. Unit tests mock all I/O; always run from repo root.

## Processing Pipeline

Six task processors orchestrated by `SoccerCamApp` (`video_grouper/video_grouper_app.py`):

```text
CameraPoller â†’ DownloadProcessor â†’ VideoProcessor â†’ UploadProcessor
                                        â†‘
StateAuditor â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ NtfyProcessor
```

- **CameraPoller:** polls camera for new `.dav` files, groups by timestamp, queues downloads.
- **DownloadProcessor:** downloads files from camera to local storage.
- **VideoProcessor:** runs FFmpeg to combine `.dav` â†’ MP4 and trim videos.
- **NtfyProcessor:** sends push notifications asking the user to identify game start/end times.
- **UploadProcessor:** uploads finished videos to YouTube.
- **StateAuditor:** scans video directories and queues work based on `state.json`.

### Two-Tier Processor Pattern (`video_grouper/task_processors/`)
- **PollingProcessor** (`base_polling_processor.py`): interval-based `discover_work()` (`CameraPoller`, `StateAuditor`).
- **QueueProcessor** (`base_queue_processor.py`): async queue with JSON-persisted state, `get_item_key()` dedup, max 3 retries (`Download`, `Video`, `Upload`, `Ntfy`).

### Task System, State & Config
- **Tasks** (`task_processors/task_registry.py`): all extend `BaseTask` (`CombineTask`, `TrimTask`, `YoutubeUploadTask`, `GameStartTask`, `GameEndTask`, `TeamInfoTask`).
- **State** (`video_grouper/models/directory_state.py`): per-game `state.json` (`pending â†’ downloading â†’ downloaded â†’ combined â†’ trimmed â†’ complete`) guarded by `FileLock`.
- **Config** (`video_grouper/utils/config.py`): Pydantic models loaded from INI (`shared_data/config.ini`; sections: `CAMERA`, `STORAGE`, `APP`, `PROCESSING`, `LOGGING`, `TEAMSNAP`, `PLAYMETRICS`, `YOUTUBE`, `NTFY`, `AUTOCAM`).

### External Integrations
- **TeamSnap** (`api_integrations/teamsnap.py`): OAuth 2.0 game schedules.
- **PlayMetrics** (`api_integrations/playmetrics.py`): pure-HTTP Firebase auth â†’ REST API (no browser).
- **TTT** (`api_integrations/ttt_api.py`, `moment_api_client.py`, `integrations/`): checked by `tests/contracts/test_ttt_api_contract.py`.
- **NTFY** (`api_integrations/ntfy.py`): push notifications with image attachments.
- **YouTube** (`utils/youtube_upload.py`): Google OAuth 2.0 upload.
- **Dahua Camera** (`cameras/dahua.py`): HTTP/Digest auth for listing and download.
