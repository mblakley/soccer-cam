# Development setup

From a fresh clone, two commands:

```bash
uv sync          # everything needed to lint, format and run the tests
uv run pytest -m "not integration and not e2e" -n auto
```

`uv sync` with no flags is enough. The tooling lives in `[dependency-groups] dev`,
which uv installs by default. The optional extras are for things not everyone
needs:

| Extra | Adds | When you need it |
|---|---|---|
| `--extra tray` | PyQt6, and pywin32 on Windows | Working on the tray or menu-bar icon |
| `--extra service` | pywin32 | Working on the Windows service wrapper |
| `--extra dev` | PyInstaller, Cython | Building installers |

## Verifying a change

```bash
uv run ruff check                                  # lint
uv run ruff format --check                         # formatting
uv run pytest -m "not integration and not e2e" -n auto   # unit tests
```

All three must pass before you commit. `/verify` runs them together.

## What CI runs

For clip delivery changes, also run
`uv run pytest tests/e2e/test_clip_request_e2e.py -m e2e -v`.
It polls TTT through a local HTTP transport, cuts and compiles generated footage with
PyAV, and decodes the MP4 sent to each simulated upload destination. It also checks
that a cancelled or fulfilled request produces no upload if it closes after polling.

Every pull request to `main`, and every push to it, runs two workflows:

| Workflow | Check names | What it does |
|---|---|---|
| `lint.yml` | `ruff + mypy` | `ruff check`, `ruff format --check`, `mypy video_grouper/` |
| `tests.yml` | `unit tests (windows)`, `unit tests (linux)`, `unit tests (mac)` | Unit tests and the local clip delivery rehearsal on each OS |

The unit suite has to pass on Windows (the service and tray ship there), on
Linux (the Docker image) and on a Mac (the app). A failure on one OS does not cancel the other. Run the
hardware and live-server tests separately.

`live-sender.yml` checks and builds the experimental Android app in `mobile/live-sender`, only when
something in it changes.

`build-windows-service.yml` builds the installer from
`video_grouper/installer/SoccerCam.spec` on every PR and push to `main`. Right
after the PyInstaller step, the job **smoke-tests the built service**: it
registers the frozen `SoccerCamService.exe` with the Service Control Manager,
starts it against a default config (update check off, no camera, no
credentials, no network), waits for the dashboard on `127.0.0.1:8765`, checks
that `/`, `/config` and `/static/soccer-cam.css` answer 200 and that the served
stylesheet matches the checkout, then stops and removes the service. On failure
it prints the service state, the service logs and recent Application event-log
errors. This catches what unit tests cannot: things PyInstaller left out of the
bundle. Before that, `SoccerCamService.exe --tracking-check result.json` makes a
five-second clip and runs the homegrown ball-tracking steps on it, from the seam
correction to the finished video, with the packaged models and libraries. It
downloads the public models, takes a few minutes on a processor without a
graphics card, and fails the job if any step does. The same command works on an
installed copy; its log is written beside the result file. After the installer is built, the job
installs v0.6.0, upgrades it with the new installer, and checks the service's account, its rights
and that the updater refuses a release that does not match its checksum.

Neither covers the installer, the tray, a real camera, or how the
service shuts down.

To reproduce locally, fetch the bundled DirectML runtime with `uv run python
scripts/fetch_directml_runtime.py` (the spec refuses to build without it), then
build with `uv run pyinstaller --noconfirm
--distpath=video_grouper/dist --workpath=video_grouper/build
video_grouper/installer/SoccerCam.spec`, then run the steps in that workflow
step from an elevated PowerShell.

## Test suites and how long they take

| Command | Tests | Roughly |
|---|---|---|
| `uv run pytest tests/web/test_design_system.py` | 31 | 4s |
| `uv run pytest tests/web/` | ~200 | 1m |
| `uv run pytest -m "not integration and not e2e" -n auto` | ~2150 | 2m |
| `uv run pytest -m "not integration and not e2e"` (serial) | ~2150 | 3.5m |

(Measured on a 12-core laptop.) `-n auto` comes from `pytest-xdist`, which
`uv sync` installs. It is deliberately not in `addopts`: a single file or test
runs in-process, so `-s`, `--pdb` and debuggers behave as usual.

Start with the design-system guards when you touch the UI — they are the fastest
signal and they catch the mistakes that are easiest to make.

If the whole suite feels slower than the table above, look for these, each of
which has cost minutes before:

- A fresh TLS context per test. `TTTApiClient` shares one via
  `_shared_ssl_context()`; without it, `ssl.load_verify_locations` cost ~2s per
  `create_app` and dominated the run.
- A test waiting on a real timeout. Make the wait an attribute the test can
  shorten (`QueueProcessor._queue_poll_timeout`,
  `NtfyProcessor._response_poll_timeout`) or fake the clock
  (`tests/test_autocam_resume.py::_FakeClock`).
- An expensive pure computation rebuilt per test (seam detection, the leveled
  pano, a solve). Memoise it on its inputs and hand out copies — see
  `tests/web/test_stitch_calibration.py::_MemoisedMetric`.
- PyAV `reformat()` without `threads=1` in a fixture writer: swscale's
  auto-sized pool costs ~3 ms per tiny frame, and far more under `-n auto`.
- Full `gc.collect()` walks. `tests/conftest.py` freezes the import-time heap
  after collection so the per-test collect stays cheap; don't undo that.

Integration and e2e tests need real hardware or a live server:

```bash
uv run pytest -m integration
```

## Looking at the UI

You do not need a camera, a config file, or a running pipeline:

```bash
uv run python -m video_grouper.web.preview
```

That serves an index on `127.0.0.1:8799` grouping what it renders:

- **Routes** — the pages the orchestrator actually serves, labelled with the
  path each one lives at (`/`, `/config`, `/setup/camera`, `/stitch`)
- **States** — those same pages in conditions that are awkward to reproduce on
  demand, like a failed save or a rejected sign-in
- **Tally swatches** — not pages; one per capture state so the four are
  comparable side by side

The topbar links are rewritten to the rendered files, so the preview is
browsable rather than 404-ing on `/config`. `--out DIR` writes the files
instead of serving; `--port N` picks the port.

To look at it from a phone, put it on the tailnet:

```bash
tailscale serve --bg --http=8799 http://localhost:8799
# -> http://<this-machine>.<tailnet>.ts.net:8799/
tailscale serve --http=8799 off      # when done
```

`serve` is tailnet-only. Do not use `funnel`, which publishes to the internet.

Use it whenever you change anything visual. It is much faster than starting the
orchestrator, and it shows states (a failed save, a disconnected camera, a live
recording) that are awkward to reproduce for real.

## Changing the UI

The design system is documented in [UI-DESIGN.md](UI-DESIGN.md). The short
version:

- Styling goes in `video_grouper/web/static/soccer-cam.css`. One file.
- Pages are assembled from `video_grouper/web/chrome.py`, never hand-rolled.
- `tests/web/test_design_system.py` enforces both. Run it first.

If a guard fails, it is usually right — read the assertion message before
changing the test.

## Running the app

```bash
uv run python run.py                    # orchestrator + web UI on :8765
uv run python -m video_grouper.tray     # Windows tray icon
uv run python -m video_grouper.mac.main # Mac: menu-bar icon and service
```

## The seam-calibration toolkit and the camera add-on

The `/stitch` page measures the seam with `video_grouper.stitch` (the mesh
format, the seam metrics, the solver and the layer views) and takes snapshots
through the camera's stock HTTP API (`video_grouper.stitch.camera_api`). The
page imports these modules by name, so `SoccerCam.spec` lists them as hidden
imports (`STITCH_MODULES`); `tests/test_pyinstaller_spec_split.py` checks it.

Reading the camera's live mesh, applying a calibration and pulling the
pre-blend sensor layers need a root shell that only the custom Duo 3 firmware
opens. That code (`stitch_apply.py`, `seam_capture.py`, `camsh.py`) belongs to
the firmware, is never bundled in the installer or the Docker image, and is
loaded only when `SOCCERCAM_CAMERA_ADDON` names a firmware checkout
(`video_grouper/stitch/addon.py`). Without it the page still measures and saves
a profile, and says how to enable applying. The contract with the firmware,
including the `build.txt` manifest, is in `docs/CUSTOM_FIRMWARE.md`.

## The Mac app

`scripts/build_mac_app.sh` builds `video_grouper/dist/Soccer-Cam.app` and its disk
image on a Mac with an Apple chip (`uv sync --extra dev --extra tray` first).
`build-mac-app.yml` runs it, installs the app from the image, runs
`--tracking-check`, opens the app, finishes setup, and checks that the service has
every step that makes a film. On a release tag it adds the image to the release.

It is one program. Without an argument it is the menu-bar icon, and it starts itself
again as `--service` (the orchestrator and web pages) and `--processing-worker`.
`video_grouper/mac/service.py` keeps the service running, and the service ends when
the app does. Its log is `~/Library/Logs/Soccer-Cam`, settings are in
`~/Library/Application Support/Soccer-Cam`, and models as macOS compiled them (about
half a gigabyte for the ball model) in `~/Library/Caches/Soccer-Cam`.

- **Models** run through Core ML on the graphics chip. Each one is first compared
  with the processor on noise when it is opened, and runs on the processor if they
  differ or Core ML cannot open it (`inference/ort_cuda.py`). Core ML can be wrong
  without an error, so keep that check when you change its options.
- **Licensed models** are decrypted in memory, but Core ML needs a file. The built app
  puts one in a private folder while it opens the model, then deletes it together with
  what macOS compiled from it (`inference/memory_model_mac.py`).
- **The small model of the fast ball search** runs on the Neural Engine, which only
  takes 16-bit numbers and fixed sizes. The build makes such a copy of `hare.onnx`
  (`scripts/make_neural_engine_copy.py`), and `inference/hare_mac.py` compares it with
  the original on drawn balls before it is used.
- **Signature.** The app has an "ad hoc" signature: macOS can tell that it was not
  changed, but not who made it, so each person allows it once.
- **OpenCV** finds its compiled module through `sys.path`. Do not put the app's own
  folder in front of it.

## How the Windows app is installed

| Part | Runs as | Can write |
|---|---|---|
| `SoccerCamService` | `NT SERVICE\SoccerCamService`, an account Windows makes for this one service; no password, no administrator rights, no `SeImpersonatePrivilege` | the data folder, the storage folder, `HKLM\Software\SoccerCam\ServiceState` |
| `SoccerCamUpdater` | SYSTEM, only while the service has started it | everything |
| `SoccerCamTray.exe` | the signed-in user | what that user can |

The service reads a camera, a web page and videos it did not make, so assume it can be taken
over. What keeps that from becoming control of the computer:

- **Updates** (`video_grouper/update/updater.py`). All the service can do to the updater is start
  it. The updater asks GitHub itself, downloads to `C:\Program Files\SoccerCam\update`, where only
  administrators can write, requires the SHA-256 GitHub lists for the installer, checks it again
  right before running it, and takes only a version above its own. It reads nothing the service can
  write, so `config.ini`'s `github_repo` and `update_api_url` do not apply to the installed app.
  Until releases are signed, whoever can publish a release in the repository can update every
  install: the checksum comes from the same place as the file.
- **The installer** (`installer.nsi`) always installs in Program Files, and does not touch files in
  the data folder itself. `SoccerCamService.exe --allow-service-account` (`utils/service_access.py`)
  and `--protect-files` (`utils/private_files.py`) do, through handles they check: never through a
  link.
- **Folders.** The installer gives the account the data folder. On the first upgrade from a version
  that ran as SYSTEM it also gives it the storage and archive folders in `config.ini`; never later,
  when the service could have written that file. If one of them is missing then, the service stays
  SYSTEM, logs why at each start, and the next installer run tries again.
- **Choosing a folder.** The installer asks where new games go, and whether finished ones move to
  another folder. It runs `SoccerCamService.exe --allow-folder-inside` (`utils/video_folder.py`) with
  its administrator rights. The command takes one full local path, refuses links, network folders and
  folders of Windows or other programs, and records the folder in `HKLM\Software\SoccerCam`, which
  only administrators can write. An update gives access again to recorded folders only.
- **Changing it later** is a setting like the others ("Video folders" in Settings, where the tray's
  "Change video folder..." leads). It never needs administrator rights: the service makes the folder with
  what its account may do. On a drive's top folder that is what any user may do. In the Videos folder
  of the person who installed Soccer-Cam, the installer (`--allow-new-folders`) adds one entry, for
  that folder alone: list names and make folders. The service then adds itself to the folder it made,
  as its owner. It can't open, change or delete anything else in Videos. Uninstalling takes the entry
  away. An automatic update runs as SYSTEM and doesn't know the person, so an existing install gets
  the entry when someone runs the installer.
- **The person's games.** The person who installed Soccer-Cam can change and delete each game
  folder and what is in it (`utils/game_files.py`), wherever it is, without administrator rights;
  other accounts keep what they had. The service adds them as the owner of what it makes: to every
  game when it starts, and to a new one within a minute. The installer does it for games a version
  that ran as SYSTEM made, only in the data folder and recorded folders, through checked handles.
  The folder around the games is left alone, because it also holds the sign-ins. So a file moved
  into a game folder must be made where it inherits the right: use `game_files.scratch_folder`, not
  `tempfile`, whose folders are closed to everyone else.
- **What moves along.** The first start with another video folder takes over the sign-ins and what is
  known about each camera's recordings (`utils/storage_move.py`). Videos stay where they are.

Anything new that runs with administrator rights must follow the same rule: do not read, write or
run what the service can write.

## Testing an upgrade locally

Every CI build of `build-windows-service.yml` uploads an artifact,
`SoccerCam-<VERSION>-<BUILD_NUMBER>`, holding `SoccerCamSetup.exe` and the `version.json`
it was built as. A tag build is that release. Any other build is a dev build of the next
patch release after the newest `vX.Y.Z` tag, numbered by its commit count, and reports
`X.Y.Z.devN` (for example `0.5.15.dev1438`): above the last release, below the next, and in
commit order between dev builds (`scripts/stamp_version.py`).

To have an install update itself to such a build through its real updater (download,
digest check, silent install by the updater service, so no administrator prompt):

1. Download the artifact into an empty folder:
   `gh run download <run-id> -n SoccerCam-<VERSION>-<BUILD_NUMBER> -D <folder>`.
2. Serve it: `uv run python scripts/serve_test_release.py --exe <folder>/SoccerCamSetup.exe`.
   It advertises the installer under its own version from `version.json`, and refuses a
   `--version` that differs.
3. As an administrator, set the address for both services, then restart `SoccerCamService`:

   ```powershell
   foreach ($name in "SoccerCamService", "SoccerCamUpdater") {
     New-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Services\$name" -Name Environment -PropertyType MultiString -Force `
       -Value "SOCCER_CAM_UPDATE_API_URL=http://127.0.0.1:9876/repos/mblakley/soccer-cam/releases/latest"
   }
   Restart-Service SoccerCamService
   ```

   (On 0.6.0 and older: the dashboard's Settings -> APP -> `update_api_url` instead.) With
   automatic updates on, the next check installs it.
4. After it installs, its next check logs `No update needed`: it runs the version it is
   offered. Remove both `Environment` values (or clear `update_api_url`) and stop the server.
   The updater's own log is `C:\Program Files\SoccerCam\update\updater.log`.

An install from before dev builds carried their own version reports `0.0.0` and reads only
`vX.Y.Z` tags. Serve its first update with `--legacy-bootstrap`, which advertises the build as
`v0.0.1`: that install takes it once, and the build it installs reports its own dev version,
which is above `0.0.1`.

## Release checklist

- An app release is a `vX.Y.Z` tag; `build-windows-service.yml` builds it and publishes
  `SoccerCamSetup.exe`, marked Latest.
- **Never attach an installer named `VideoGrouperSetup.exe`.** With automatic updates on (the
  default), 0.5.x installs silently install a newer `vX.Y.Z` Latest release that carries that
  name, and the 1.0.0 installer does not migrate a VideoGrouper install
  (see "Upgrading from 0.5.x" in `docs/GETTING_STARTED.md`).
- Model releases (`field-outline-vX.Y.Z`, ...) are published with `--latest=false`.

### Video folders: check on a Windows install of the release

The install job in CI covers the permissions, a folder the service makes in Videos, and a file it
saves there. Check these by hand with the signed installer:

- [ ] The installer's page asks for the folder for new games and, when ticked, the one for finished
      games. After setup, Settings shows both.
- [ ] Videos has one new entry, `NT SERVICE\SoccerCamService`, for that folder only.
- [ ] Settings, Video folders: choose Videos, then a second drive. Each time Soccer-Cam makes its own
      folder there and the next game is saved in it.
- [ ] A finished game is moved to its folder completely and still opens from the dashboard.
- [ ] A folder that can't be used, and a network folder, are refused with a message next to the field.
- [ ] Unplug the drive in use: the tray says so, and another folder can be chosen on the page it opens.
