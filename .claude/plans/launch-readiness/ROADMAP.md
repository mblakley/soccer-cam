# Launch readiness — verified audit of the installable product

**Audited 2026-11-28** against `origin/main` @ `6d251c2`. Scope: `video_grouper` as a person installs and
runs it (installer, dashboard, pipeline, the Team Tech Tools integration). Training and firmware work are
out of scope and stay in `training/docs/`.

The findings started as leads from an external review earlier the same day. Each was re-checked in the
code and is recorded here only as far as the code supports it. Nothing was built, installed or run for
this audit; behaviour of a frozen build comes from reading the spec, the code and the fix commits.

- **Effort key:** **S** under 2 hours · **M** half a day to a day · **L** 2–3 days.
- **Status key:** `[ ]` open · `[~]` fix exists, not merged · `[x]` done (add the date and PR).

## Verdict

**`main` is not releasable today.** The latest release, v0.5.14 (2026-08-05), predates the two regressions
below, so nobody running a release is affected yet. A build cut from `main` now installs a service that
exits at startup. Four smaller defects make features report or produce the wrong thing without an error.

## Blockers (fix before the next release)

| ID | Item | Effort | Status |
|---|---|---|---|
| L1 | The service built from `main` exits at startup and serves no dashboard | S–M | `[~]` PR #165 open, mergeable |
| L2 | No workflow runs the tests, and nothing starts the built service | M | `[ ]` |
| L3 | Four remote commands report success without doing anything | S | `[ ]` |
| L4 | Moment clips are never cut from the broadcast view; tags on a finished game produce nothing | S–M | `[ ]` |
| L5 | Clip requests fall back to the untrimmed recording, so clips start early | S | `[ ]` |

### L1 — the installed service does not start

- `video_grouper/integrations/registry.py:71-72` finds port implementations at runtime with
  `pkgutil.iter_modules` and raises `LookupError("no implementation of … accepted this install")` at `:89`
  when none is found. Nothing imports those modules statically, and
  `video_grouper/installer/VideoGrouper.spec:181` has `hiddenimports=[]`, so a frozen build has none.
  Introduced by #160, which is not in v0.5.14.
- Separately, `VideoGrouper.spec:180` bundles only the phase model (`datas=PHASE_MODEL_DATAS`), while
  `video_grouper/web/chrome.py:20` reads `STATIC_DIR = Path(__file__).parent / "static"` and
  `video_grouper/web/auth_server.py:1265-1269` mounts it. That failure is caught
  (`video_grouper/video_grouper_app.py:953-954`), so the service would keep running with nothing listening
  on the dashboard port.
- Both are fixed in PR #165 (`35cf4a9` collects the integration packages, `0162078` bundles `web/static`).
  Neither commit is on `main`.
- **Done when:** #165 is merged, a build from `main` is installed on a clean machine, and the dashboard
  answers on its port.

### L2 — nothing would have caught L1

- `.github/workflows/` has `lint.yml` (ruff and mypy only), two build workflows and the native-loader build.
  No workflow runs `pytest`, and no step starts the built executable.
- `tests/test_pyinstaller_spec_split.py:36,45` checks the root `VideoGrouperService.spec` and
  `VideoGrouperTray.spec`, which CI and `build-installer.ps1` do not build. The spec that ships is
  `video_grouper/installer/VideoGrouper.spec`. The seam-calibration bundling added in #137 went into the
  root spec for the same reason (see L10).
- **Do:** run the unit suite in CI; point the spec test at the shipping spec; add a step that launches the
  built service and waits for the dashboard to answer. PR #143 (open) is related.

### L3 — remote commands that only log

`video_grouper/api_integrations/command_executor.py:60-82`: `restart`, `start_recording`, `stop_recording`
and `delete_old_files` log a line and return `{"success": True, …}`; two are commented as placeholders.
`skip_download` (`:84`) is real. The executor is live (`video_grouper_app.py:652`), and
`tests/test_command_executor.py:35-47` asserts the placeholder success.
**Do:** return `success: False` with "not supported" for anything not implemented, drop those names from
`SUPPORTED_COMMANDS` until they are, and change the tests to match.

### L4 — moment clips and the broadcast view

- `video_grouper/task_processors/clip_discovery_processor.py:68` skips any recording whose status is not
  `trimmed` or `uploaded`. No code sets a group status of `uploaded`.
- The broadcast file is only offered once a render has finished:
  `video_grouper/task_processors/recording_locator.py:135`
  (`_RENDER_DONE_STATUSES = ("pipeline_complete", "ball_tracking_complete", "complete")`).
- The two sets never overlap. So a clip is cut only while a recording is exactly `trimmed`, always from the
  full-field file, and a tag that arrives after the game has finished processing never becomes a clip.
- No test references `ClipDiscoveryProcessor`.
- **Do:** accept the finished statuses, cut from the broadcast file when it is ready, and add tests for a
  recording in each status.

### L5 — clip requests on an install without a broadcast render

`video_grouper/task_processors/clip_request_processor.py:370` returns
`find_processed_video(dir) or find_combined_video(dir)`. Request offsets are on the trimmed game-clock
timeline (same function's docstring), `combined.mp4` is untrimmed, and `recording_locator.py:7` already says
it "is never a clip/reel source". Reels were fixed for exactly this in #150. With the pipeline off, which is
the default (L14), every request takes the fallback.
**Do:** fall back to the trimmed `<slug>-raw.mp4` (`find_trimmed_raw_video`, `recording_locator.py:111`).

## Should fix soon

| ID | Item | Effort | Status |
|---|---|---|---|
| L6 | Seam correction writes a file with no audio; later steps then find no whistles and render silent video | S–M | `[ ]` |
| L7 | Device sign-in through TTT (PR #156) is open and conflicts with `main` | M | `[~]` |
| L8 | The Windows installer and executables are not code-signed | M plus a certificate | `[ ]` |
| L9 | The compiled model loader is built but never shipped; releases use the Python fallback | S–M | `[ ]` |
| L10 | The seam-calibration toolkit is not in the installer or the Docker image | S–M | `[ ]` |
| L11 | Binding the dashboard to a LAN address exposes every page without a login | M | `[ ]` |
| L12 | A stitch profile pulled from TTT is saved but not used by renders unless configured by hand | S | `[ ]` |
| L13 | The contract test still lists two TTT routes as missing that now exist | S | `[ ]` |

- **L6.** `video_grouper/pipeline/steps/stitch_correct.py:228-232` opens the output with a video stream
  only and decodes video only, then `:284` points `input_path` at that file. `phase_detect` and `render`
  read `input_path`; `video_grouper/inference/phase_detector.py:274-281` returns no whistles for a file with
  no audio stream. Only happens when `stitch_profile_path` is set (default empty, `pipeline/presets.py:55`).
- **L7.** `git branch -r --no-merged origin/main` lists `origin/feat/ttt-device-sign-in`; `main` has no
  device-auth or PKCE code. `PLAN.md` phase 6 tracks it.
- **L8.** No signing step in `.github/workflows/build-windows-service.yml`; the only matches for
  signing terms in the repo are `codesign_identity=None` in the root specs.
- **L9.** `.github/workflows/build-native-loader.yml:98-104` uploads artifacts that no release workflow
  downloads; `video_grouper/ball_tracking/secure_loader.py:34-42` falls back on `ImportError`.
- **L10.** `video_grouper/web/stitch_calibration.py:155-159` looks for the `vpe` toolkit beside a source
  checkout or under the frozen bundle; the shipping spec bundles neither it nor `runtime`, and
  `video_grouper/Dockerfile` copies only `video_grouper/`. The page loads and says calibration needs a
  source checkout (`:190-192`).
- **L11.** The default bind is loopback (`video_grouper/utils/config.py:517`). The Host and Origin checks at
  `web/auth_server.py:1334-1379` stop cross-site browser requests, not a client on the same network. The
  stitch page tells users to bind to the LAN address for phone calibration
  (`web/stitch_calibration.py:3735-3738`), which also exposes `/config`, `/setup/*`, reprocess, skip,
  sign-out and update. `video_grouper/docs/docker/README.md:188` already states the server is
  unauthenticated. **Do:** scope a LAN bind to the calibration routes, or require a one-time code shown on
  the machine.
- **L12.** `video_grouper/utils/stitch_remap.py:17-20`; the setting is commented out in
  `video_grouper/config.ini.dist:145-146`.
- **L13.** `tests/contracts/test_ttt_api_contract.py:54-63` lists `POST …/device-link/register` and
  `PUT …/device-link/stuck-downloads` under `KNOWN_MISSING` "until the vendored subset is refreshed". Both
  routes are in TTT's published schema as of 2026-11-28. Refresh `tests/contracts/ttt_api_subset.json` and
  remove the two entries.

## Known and accepted for now

- **L14 — the homegrown pipeline is off on a fresh install.** `video_grouper/pipeline/config.py:39`
  (`enabled: bool = False`); the setup wizard seeds it disabled because the detect step needs a model source
  the wizard does not collect (`video_grouper/web/setup/router.py:1685-1693`). A new install uploads the
  trimmed full-field video. A product decision, not a defect.
- **L15 — the distributed worker acknowledges tasks without running them**
  (`video_grouper/worker/__main__.py:101-108`). Nothing enqueues work yet (`enqueue_task` has no caller), so
  it is harmless today and becomes silent loss the day something does.
- **No macOS build exists.** Release artifacts are the Windows installer and a Docker image.
- mypy ignores errors in 61 modules (`pyproject.toml:276-341`).

## Leads that did not hold up

- "The service crashes because `web/static` is missing." The static failure is caught; the crash is the
  uncollected integration plugins (L1).
- "soccer-cam does not pull saved stitch profiles from TTT." It does, since #160
  (`video_grouper/task_processors/device_link_processor.py:145-179`). What is missing is L12.
- "Reactive corrupt-segment recovery shipped in #141." It shipped in #92 (2026-06-25).
- "The virtual-operator work is on `main`." Only its kickoff notes are; the work is on unmerged branches.

## Docs brought up to date with this change

- `.claude/plans/ttt-integration-ports/PLAN.md`: automatic registration and stitch-profile pull marked
  done (both shipped in #160), with what remains.
- `.claude/plans/youtube-byo-quota/ROADMAP.md`: status line updated to match the progress recorded further
  down the same file.
- `.claude/plans/moment-clips/`: the four phase docs still said NOT STARTED; they now point at the roadmap's
  2026-07-03 reconciliation, and the roadmap notes #150, #160 and the open defects L4/L5.
- `training/docs/ROADMAP.md`, `training/ROADMAP.md`, `TODO.md`: dated notes saying what each still covers.
- `training/docs/STATUS.md`: a dated entry pointing here.

There is no roadmap for the installable product as a whole. Product work is recorded as dated entries in
`training/docs/DECISIONS.md` and in the feature plans under `.claude/plans/`. This file is the first
product-wide list; keep it current or replace it with a proper product roadmap.

## Not verified

- Anything requiring a built installer, a camera, or a live upload.
- Whether open PR #172 (credential scrub) is complete; it was not reviewed here.
