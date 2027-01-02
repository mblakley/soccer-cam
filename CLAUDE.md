# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Soccer-cam (video-grouper) is an automated pipeline for downloading, processing, and uploading soccer game videos from IP cameras (Dahua, Reolink). The orchestrator runs as a Windows service or a plain Python process on Linux/Docker. It hosts a FastAPI web app on loopback (port 8765) that serves the dashboard, configuration editor (`/config`), and onboarding wizard (`/setup/*`) — Linux/Docker users get full UI parity with Windows. On Windows, a small PyQt6 tray icon parents AutoCam (when `[BALL_TRACKING].provider = autocam_gui`) and offers Open Dashboard / Restart Service / Exit shortcuts; otherwise the tray is unnecessary.

## Task Execution Rules

**Every task must be verified end-to-end before reporting success.**

1. **Define done before starting.** Before launching anything, state what "success" looks like — a specific output, a process running with expected logs, a file that exists with expected content.

2. **Verify each step before proceeding to the next.** Never chain steps on assumption. After step A completes, confirm its output is correct before starting step B. If A produces files, verify they exist and are valid. If A starts a process, confirm it's running AND producing expected output.

3. **Wait for real evidence.** "Launched" is not "running". "Running" is not "producing results". Check actual output — log lines, result files, GPU utilization, process status. If you can't verify within 60 seconds, set up a check and come back.

4. **Never report success prematurely.** Don't say "training started" until you see the first batch processing. Don't say "file transferred" until you verify the size/checksum matches. Don't say "process is working" from a single log line — wait for sustained progress.

5. **When something fails, fix the root cause.** Don't retry blindly. Understand WHY it failed (permissions? corrupt file? wrong path? process died?) and fix the underlying issue. If the same failure pattern has happened before, fix it permanently.

6. **Track what's actually running.** Maintain awareness of every background process. Know their PIDs, what they're doing, and when they last produced output. A process that hasn't logged in 10 minutes may be dead.

7. **In automated chains, warnings don't exist.** Every guard must hard-fail (non-zero exit,
   refuse to proceed) — a warning printed into a log no chain reads is not a guard. If a tool
   detects that its inputs violate the operator's stated intent, it stops; it does not warn
   and continue. (Added 2026-07-24 after the first-window trap bit a third time, the second
   time sailing past an existing soft warning.)

## Rotated games (read before writing ANY video decode)

**Some games are rotated.** About 8 of 103 store upside-down pixels plus a display-matrix tag
(`rotation=-180`). cv2 applies the tag; **PyAV and ffmpeg-libav ignore it**, so a PyAV decode that skips
rotation puts every detection/label/polygon in the wrong frame while every hash still matches.

- **Canonical source:** `game.json` `video_rotation` beside the video (the resolved video's display tag;
  `0` or `-180`). Never derive a flip from `orientation` or `needs_flip` (stale/provenance only). Full rule:
  `training/docs/DECISIONS.md` 2026-06-26 and 2026-12-06.
- **One helper:** `video_grouper/utils/video_rotation.py` (`frame_rotation`, `apply_display_rotation`,
  `refuse_rotated`, `RotatedVideoError`). Product code (`video_grouper/`) cannot import from `training/`.
- **Any PyAV decode path MUST** either apply rotation (`training.data_prep.segment_decode.iter_frames_from_segments`
  with `video_rotation`, or `apply_display_rotation(img, frame_rotation(frame))`) **or refuse** with
  `refuse_rotated(frame, path)`. Product steps refuse (customer recordings are untagged today). Silently
  ignoring a tag is a bug.
- `tests/test_decode_rotation_guard.py` fails if a file calls `av.open(` without being classified there
  (handles / refuses / autodetect / no-pixels). There is no "known gap" status.

## Game Naming Convention

All games use this format everywhere — tiles, labels, shards, manifests, configs:

```
{team}__{date}_vs_{opponent}_{location}
```

Examples:
- `flash__2024.06.01_vs_IYSA_home`
- `heat__2024.05.31_vs_Fairport_home`
- `flash__2024.09.27_vs_RNYFC_Black_home`
- `heat__2024.07.20_Clarence_Tournament`

Rules:
- Team prefix: `flash` or `heat` (lowercase)
- Double underscore `__` separates team from date
- Date format: `YYYY.MM.DD` (sortable, unambiguous)
- Single underscore `_` between words
- Location: `home`, `away`, or omitted for tournaments
- No spaces, no parentheses, no dashes in game IDs
- Tournament names: `{team}__{date}_{Tournament_Name}`

The game registry (`F:/training_data/game_registry.json`) is the source of truth for all game IDs and their video source paths.

## File Organization Rules

**Do not create files without considering where they belong.** Follow these rules:

1. **No one-off scripts.** If you need to run something once, use inline Python via `uv run python -c` or a heredoc. Do not create `.py` or `.bat` files for throwaway tasks.
2. **No test/debug files in the codebase.** Files like `test_share_access.py`, `run_heat2.py`, temp scripts — these go in `/tmp` or are run inline, never committed.
3. **Every new file needs a home.** Before creating a file, identify which directory it belongs in based on the project structure below. If it doesn't fit anywhere, reconsider whether it's needed.
4. **Prefer editing existing files** over creating new ones. A new function in an existing module beats a new module.
5. **Clean up after yourself.** If a file was scaffolding or is superseded, delete it in the same session.

### Web UI

The orchestrator's pages are assembled from `video_grouper/web/chrome.py` and
styled by the single shared stylesheet `video_grouper/web/static/soccer-cam.css`
(also served to the annotation tools at `/shared/soccer-cam.css`). Never add a
page-level `<style>` block with its own tokens — see `docs/UI-DESIGN.md`, and
run `uv run pytest tests/web/test_design_system.py` before committing UI work.
Preview every page with `uv run python -m video_grouper.web.preview`.

### Training pipeline, server storage, GPU workers

Moved to `.claude/rules/training.md` (loads automatically when you open a `training/` file).
**Read it before any training, the GPU training server, or worker task** — it holds the storage
rules (F:/D:/G:, never C: for temp), the pull-local-process-push rule, pipeline-state audit checks,
and the one canonical worker-deploy procedure. Camera firmware work lives in its own repository,
https://github.com/mblakley/reolink-duo3-tweaks, with its own rules.

## Build & Development Commands

Package manager: `uv` (not pip)

See `docs/DEVELOPMENT.md` for setup, test timings, and the UI preview command.

```bash
# Everything needed to lint, format and test. No flags required.
uv sync

# Extras, only if you need them: tray = PyQt6, service = pywin32,
# dev = PyInstaller/Cython for building installers.
uv sync --extra tray --extra service

# Run the main application
uv run python run.py

# Run the tray GUI
uv run python -m video_grouper.tray

# Run as Windows service
uv run python -m video_grouper.service
```

### Testing

```bash
# All tests
uv run pytest

# Single test file
uv run pytest tests/test_camera_poller.py

# Single test method
uv run pytest tests/test_dahua_camera.py::TestDahuaCameraAvailability::test_check_availability_failure -v

# Unit tests only (skip integration/e2e) -- run them in parallel (pytest-xdist)
uv run pytest -m "not integration and not e2e" -n auto

# Integration tests only
uv run pytest -m "integration"
```

`-n auto` is not in `addopts` so a single file or test still runs in-process
(debuggers, `-s`, `--pdb` work as usual); add it for whole-suite runs.

Test markers: `slow`, `integration`, `e2e`. A test that drives real processor
instances against wall-clock sleeps is `integration`, wherever it lives. Unit
tests must not wait on real timeouts: make the wait an attribute the test can
shorten, or fake the clock (see `tests/test_autocam_resume.py::_FakeClock`). Async tests use `asyncio_mode = "strict"` — always use `@pytest.mark.asyncio` on async test functions.

### Linting & Formatting

```bash
uv run ruff check --fix    # lint + autofix
uv run ruff format          # format
uv run pre-commit run --all-files  # run all pre-commit hooks
```

Ruff config: double quotes, spaces, target Python 3.13.

## Architecture

### Processing Pipeline

The app runs 6 task processors orchestrated by `SoccerCamApp` (video_grouper/video_grouper_app.py):

```
CameraPoller → DownloadProcessor → VideoProcessor → UploadProcessor
                                        ↑
StateAuditor ──────────────────────── NtfyProcessor
```

**CameraPoller** polls the camera for new .dav files, groups them by timestamp, and queues downloads.
**DownloadProcessor** downloads files from the camera to local storage.
**VideoProcessor** runs FFmpeg to combine .dav→MP4 and trim videos.
**NtfyProcessor** sends push notifications asking the user to identify game start/end times.
**UploadProcessor** uploads finished videos to YouTube.
**StateAuditor** scans all video directories and queues work based on state.json status.

### Two-Tier Processor Pattern

All processors extend one of two base classes in `video_grouper/task_processors/`:

- **PollingProcessor** (`base_polling_processor.py`): Discovery-based. Runs `discover_work()` on an interval. Used by CameraPoller and StateAuditor.
- **QueueProcessor** (`base_queue_processor.py`): Work-processing. Maintains an async queue with JSON-persisted state, deduplication via `get_item_key()`, and max 3 retries. Used by Download, Video, Upload, and Ntfy processors.

### Task System

Tasks are registered in `task_processors/task_registry.py` for serialization/deserialization. Key task types: `CombineTask`, `TrimTask`, `YoutubeUploadTask`, `GameStartTask`, `GameEndTask`, `TeamInfoTask`. All extend `BaseTask`.

### State Management

Each video group directory gets a `state.json` tracking file states: `pending → downloading → downloaded → combined → trimmed → complete`. State is read/written with `FileLock` for concurrency safety (`video_grouper/models/directory_state.py`).

### Configuration

Pydantic models in `video_grouper/utils/config.py`. Loaded from INI file (default: `shared_data/config.ini`). Sections: CAMERA, STORAGE, APP, PROCESSING, LOGGING, TEAMSNAP, PLAYMETRICS, YOUTUBE, NTFY, AUTOCAM.

### External Integrations

- **TeamSnap** (`api_integrations/teamsnap.py`): OAuth 2.0, fetches game schedules
- **PlayMetrics** (`api_integrations/playmetrics.py`): pure-HTTP client (Firebase auth → PlayMetrics REST API); no browser
- **TTT** (`api_integrations/ttt_api.py`, `moment_api_client.py`, and the ports under `integrations/`): the TTT service API. Every call the client makes must exist in that API; `tests/contracts/test_ttt_api_contract.py` checks it
- **NTFY** (`api_integrations/ntfy.py`): Push notifications with image attachments
- **YouTube** (`utils/youtube_upload.py`): Google OAuth 2.0 upload
- **Dahua Camera** (`cameras/dahua.py`): HTTP/Digest auth for file listing and download

### Test Conventions

- Global fixtures in `tests/conftest.py`: `mock_ffmpeg`, `mock_file_system`, `mock_httpx`, `temp_storage`, `mock_config`, `cleanup_asyncio_tasks`
- Unit tests mock all I/O; integration tests use temp directories with real processor instances
- Always run from project root for proper path resolution

## Verification

Always verify changes before committing. CI runs the same gates: `lint.yml` (ruff, mypy), `tests.yml` (unit tests on Windows and Linux), and `build-windows-service.yml` (builds the installer and smoke-tests the installed service):
1. `uv run ruff check` — must pass with no errors
2. `uv run ruff format --check` — must show no reformatting needed
3. `uv run mypy video_grouper/` — must pass
4. `uv run pytest -m "not integration and not e2e" -n auto` — all unit tests must pass (a few minutes)
5. UI work: `uv run pytest tests/web/test_design_system.py`

Use `/verify` to run all checks at once.

## Documentation Rules

The git repo is the source of truth for all project knowledge. Claude memory is for user preferences only — project state goes in these files under `training/docs/`:

| File | Purpose | When to update |
|------|---------|----------------|
| `STATUS.md` | What's happening right now | Start AND end of every work session |
| `DECISIONS.md` | Why we chose X over Y | When choosing between approaches |
| `EXPERIMENTS.md` | What we tried, what happened | After every experiment or significant test |
| `GAMES.md` | Per-game quality observations | When learning something about a specific game |
| `ROADMAP.md` | High-level plan with checkboxes | When tasks complete (add dates) |

### Rules

- **Read STATUS.md before starting work** — don't duplicate effort or miss context from prior sessions.
- **Never store project state in Claude memory** — if it's about the project (not user preferences), it goes in a doc file and gets committed.
- **Failed experiments are required reading** — before trying something, check EXPERIMENTS.md. Don't repeat failures.
- **Decisions are permanent** — never delete a DECISIONS.md entry. If reversed, add a new entry explaining why.
- **Dates on everything** — every STATUS.md update, every experiment, every decision gets a date.
- **Commit docs with code** — documentation updates should be committed alongside the code changes they describe.
- **Don't document chores** — data cleanup, disk space management, file copies, directory renames are operational work. Only document things that affect the project's direction: architectural choices, experiment results, dataset changes, model improvements.

## Workflow — delivering a change

**Use `/deliver <change>` for every product feature or fix** (`.claude/skills/deliver/SKILL.md`):
fresh worktree off `origin/main` → plan → implement with tests → local gates (Verification above) →
`/code-review` + `rules-reviewer` agent → docs in the same PR → PR → green CI → merge → deploy/pull
where it runs → remove worktree. Research/experiments follow `training/docs/` conventions instead,
on their own branch, and are never deleted.

**Definition of Done:** merged via PR on green CI; verified where it runs (server `git pull` + process
producing output, camera, or installer as a customer would); docs updated in the same PR (STATUS/
DECISIONS/EXPERIMENTS as applicable); nothing stranded (nothing uncommitted or unpushed). Merge with
`gh pr merge <n> --squash` and keep the branch.

**Public repository.** Describe every change by what it does. No private planning, no references to
other repositories' internal trackers or item numbers, no business matters (pricing, plans,
strategy, release-readiness reviews of other products), and no reverse-engineering material beyond
what the repository already documents. This project is always in a released state; there is no
"launch" here. Describe where training labels came from truthfully and without naming third-party
models: "human-set" for placements a person made; a hint a person reviewed or corrected is described
as exactly that; machine-generated targets from another model are "labels from a reference model".
How such labels were generated is not recorded here.

**Nothing read from a real recording goes in** — not in a commit on any branch, not in a PR title or
description: pixel positions, outlines, marks, detections, counts tied to a named game, file hashes
of game data, game dates, opponents, venue names. Keep such material in the private artifacts folder
outside the repository and refer to it by a neutral label (game A, game B). Tests use made-up data
(year 2099). Older files that hold such material are not a precedent. A PR check
(`scripts/check_recording_data.py`) catches only the obvious cases, so read your own diff.

**History.** History was rewritten on 2026-11-28. Any clone or worktree created before then must be
re-cloned or hard-reset to the rewritten remote before use, and no branch or commit from before that
date may be pushed.

Hooks enforce part of this (`.claude/hooks/`): `guard-git.sh` blocks commits on `main` or in the
primary checkout and pushes to `main`; `format-edited-file.sh` runs ruff on each edited `.py`;
`stranded-work.sh` stops a turn from ending with uncommitted or unpushed work.

- Start sessions in Plan mode (Shift+Tab twice) for non-trivial changes
- Worktrees: `git fetch origin && git worktree add -b <type>/<name> ../soccer-cam-<name> origin/main`
- `/verify-app` adds integration tests and a startup check on top of `/verify`
