# FLEET.md — machine roles and orchestration

*Created 2026-07-24 at the Virtual Operator arc kickoff (from Mark's kickoff brief §6, plus
the same-day CPU amendment). Every rule here was paid for by an incident in the prior arcs.
Roles and patterns are stable; verify specific paths/task names/guard versions against the
machines on first contact — this doc describes roles and patterns, not live state.*

## 1. The fleet at a glance

| Machine | GPU / compute | Role | Availability | Data locality |
|---|---|---|---|---|
| **Server** (GPU training server) | GTX 1060 6GB; **slow/low-spec CPU** | Always-on anchor: orchestration + chain ownership, instrument evals/dumps, data home | 24/7 (the reliable box) | F:\ game archives + eval-game video; G:\ballresearch analysis outputs; F:\archive\ |
| **4070 laptop** (JARED-LAPTOP, Lenovo LOQ 15ARP9) | RTX 4070 Laptop 8GB; Ryzen 7 7435HS, 16 GB | **Primary GPU worker** (Mark 2026-12-06), queue-fed (§8); CPU-heavy batch analysis node (Mark 2026-07-24); remote host for test stacks and heavy test runs | **Full-time and exclusive to us** (Mark 2026-12-06) | `C:\sc-worker` (§8): code by git archive, inputs staged with sha256 |
| **FORTNITE-OP** | RTX 3060 Ti 8GB | **Overflow GPU worker** behind the 4070 (2026-12-06): guarded queue, yields to gaming | **Daytime only**: sleeps overnight (Mark 2026-12-06); interruptible by gaming | Stores must be STAGED to local disk before jobs run |
| **Host laptop** | i7-1270P, Iris Xe 96EU | **The product-target machine.** DirectML eval path certified to-the-digit vs server | Mark's machine | — |

## 2. Job placement (decision table)

| Job class | Where | Why |
|---|---|---|
| Training runs (hn4-recipe, ~40 ep) | **4070** (1.5–2h) → F-OP queue (3–4h, interruptible) → 1060 (6h+, last resort) | Raw speed; F-OP absorbs overflow via the guard |
| Full-game candidate dumps | 4070 **if** the game's clips are staged locally (~12 GB); else 1060 | ~5h on 1060 vs ~1.5h on 4070 — but only after paying the one-time staging cost |
| Instrument evals (SPC/Iron/FAIR windows) | **1060, always** | Eval-game video lives on its local F: — moving it costs more than the GPU gains |
| **CPU-HEAVY batch analysis** (replay sweeps, oracle ladders, parameter fits, bootstraps at scale) | **4070 CPU** after staging inputs to its local disk (stage-then-run) | **Amendment (Mark 2026-07-24): the server CPU is slow/low-spec; the 4070's CPU is fast.** Inputs stay canonical on the server; results push back on completion |
| Light CPU reads (paired reads, compose_verdict, small autopsies, power sims) | Server CPU or host laptop | Small enough that locality beats speed; never occupies a trainer |
| **Product-floor numbers** (fps, DirectML recall) | **Host laptop ONLY** | It is the certified product path; a 1060/4070 number is not a product number |
| Long chains / overnight orchestration | **Server owns it**; 4070 and F-OP are workers | Only the always-on box may own a chain; laptops disappear |
| Secondary trains (seed replicates, safety pairs) | F-OP queue | The guard makes interruption free; primary results shouldn't wait on gaming |

## 3. Orchestration patterns (use these, don't reinvent)

- **Queue + guard (F-OP):** name-ordered job files; the guard dispatches when the GPU
  is free and **yields unconditionally when nvidia-smi shows a game process** —
  physical signal, never a presence beacon alone (a dead beacon once read "idle" and
  a training crashed the box mid-Fortnite). Stale beacon fails safe to "present."
  Jobs resume from best.pt across pauses.
- **One runner on every GPU worker (2026-12-07):** the laptop, the server and the gaming PC all run
  `sc_worker/queue_runner.ps1`, set up by a box-local `<root>\runner\worker.json` (queue and log dirs,
  memory floor, and optionally a run window and the game guard; never in this repository) and
  deployed only with `deploy_worker.ps1 -Mode GateQueue -Machine <host> -Root <root>`. The root may be
  on a drive only the worker has (the server's `G:`): the deploy builds worker paths as strings and
  never resolves them on the PC it runs from. One job format everywhere: `{"desc","cmd"}` plus
  optional `code_sha` (refused unless `<root>\code\<sha8>\REVISION` holds it), `resumable`, `est_min`, `not_before`. A windowed queue requires a positive `est_min`.
  Windows start and close on the same day. Jobs run one at a time in ordinal name order; the log
  streams to `<logs>\<job>.log`; exit 0 = done, anything else = failed (never retried by the runner),
  except that exit 75 from a `resumable` job means it yielded: it goes back to pending unchanged (no
  failure, no preemption count) and starts again in name order, after any startable job that sorts
  before it (with none, it waits 5 min instead of restarting at once). A job decides whether to yield by asking the runner's own dispatch rule:
  `queue_runner.ps1 -Name <queue> -Config <worker.json> -Startable [-Before <job>]` prints the pending
  jobs it could start now (not_before passed, inside the window, `est_min` x 1.3 fits, no handover
  pause) and exits 0 if there are any, 1 if none, 2 if the query fails. Every job gets `SC_QUEUE_RUNNER`, `SC_QUEUE_NAME`,
  `SC_QUEUE_CONFIG` and `SC_QUEUE_JOB` in its environment for that call (`-Before $env:SC_QUEUE_JOB`).
  On the gaming PC the guard (`game_detect.ps1`, the former standalone guard's detection) stops the job's
  whole process tree when a game takes the GPU and requeues it with a cooldown; at the window's close a
  resumable job is paused until the next opening. A new runner takes over at the next gap
  (`deploy_worker.ps1 -WhenIdle`). The handover holds pending jobs, verifies the old process tree has
  stopped, and starts the new runner paused. It releases jobs after the new process and heartbeat are
  confirmed. Failed startup restores the old tasks, files, and pending jobs. A code-only redeploy keeps
  the task names: each existing queue task must already run `<root>\runner\queue_runner.ps1` for its
  queue, so its action is left as it is (Windows refuses an action change on a Password-logon task
  without the password, and the handover never holds it). A task whose action differs is refused
  before anything changes, dry run included; use a new task name for that. Dry runs check
  staging and queue access without moving a job (they create the queues' empty dirs once every check
  has passed, so a first install can be dry-run). Staged backups and `handover.log` remain available
  for recovery. Task registration uses Password logon under the worker account so the runner and
  handover can run without a console login. Before moving a queue, redirect its producers and drain
  legacy script jobs. The new runner accepts JSON jobs only. A legacy dispatcher that runs its script
  from `pending` is handed over with `-BusyDir`/`-HoldDir` naming that `pending` and a `-BusyMatch`
  that matches the running script's process, so the running script counts as busy and is never
  moved. The `cmd` must keep job work in its foreground process tree.
  The overflow worker's environment mirrors the primary worker's venv and code archive, so
  `sc_worker/b008c_4070.ps1 -Root <root> -NoPowerMode` runs the same `propose` command. Set `-Share`
  explicitly or set `job_defaults.b008c_share` in the box-local `worker.json` for the publish target.
- **Checkpoint waiter (per-arm overlap):** don't serialize train-all-then-eval-all.
  The waiter installs each checkpoint as it lands and immediately starts that arm's
  evals on the 1060 while the next arm trains on the 4070. This alone cut a verdict
  timeline by ~4 h.
- **Stage, then run:** F-OP and the 4070 pull stores/clips to LOCAL disk before the
  job starts (store-pulls inside a queue's cmd context have failed; network mounts
  mid-train are fragile). One verified copy, then compute against local data.
- **Scheduled tasks, not Start-Process:** WinRM session teardown kills child
  processes. Anything that must survive a disconnect runs as a scheduled task.
- **Monitors + ntfy:** every chain writes a status file; a monitor watches phase
  transitions and silent death; milestones ntfy Mark. Chains are checkpointed so a
  cycle/relaunch loses no completed work (skip-if-exists on builds/chunks).
- **Single owner per resource:** one writer per dump dir, one chain per GPU. The one
  parallel-dump experiment raced the chain's own dump and killed both. Parallelism
  comes from the waiter pattern across machines, not two writers on one target.

## 4. Reliability rules (each one is a scar)

1. **Verify the checkout inside the chain.** A single-branch clone made a new branch
   unfetchable; the chain silently ran old code and died an hour later on an unknown
   flag. Chains now hard-gate on HEAD + a feature probe before running anything.
2. **In automated chains, warnings don't exist** (CLAUDE.md rule 8). Guards hard-fail
   or they aren't guards — the SPC-FULL instrument shipped broken past a soft warning
   printed into a log nothing reads.
3. **Clean restart beats warm resume when the run is a comparison.** An auto-resume
   after a reboot gave one factorial cell ~70 effective epochs vs the others' 40 —
   killed and re-run from scratch. Resume is for convenience jobs, not for arms of an
   experiment.
4. **NTP on every box.** The fleet ran ~2.2 h slow for a day; artifacts carried mixed
   clocks. Ordering provenance is by git history, but don't make it necessary. Never
   sync a clock mid-pipeline — bank artifacts first.
5. **Check, don't assume — including the time and the queue state.** Minutes-old
   statuses were once misread as stale via a wrong wall-clock model; "two trainer
   processes" was once a launcher parent/child, not a double dispatch. Read the
   physical signals (nvidia-smi, PIDs, mtimes) before acting.
6. **Import-light workers.** GPU workers import leaf modules only (the package root
   is lazy via PEP 562); no worker needs the full app dependency tree.
7. **Archive when an arc closes** (e.g. F:\archive\geodet_phase2): stores, pkls,
   checkpoints, labels, logs — then the working dirs are disposable.
8. **Never copy code to a machine by hand (2026-12-23).** A zip of one worktree lacked a tracked
   file and ran only after someone patched it in place, and nothing recorded what had run. Use a Git
   checkout at a pushed revision, or run on a box that has one and read the inputs over SMB.
9. **File copies must use the wired network (2026-12-23).** SMB Multichannel picks the path that
   claims the highest speed, and a VPN adapter on both ends claimed more than the 1 Gbps cable, so
   copies ran under 2 MB/s through a relay. It is off on the server
   (`Set-SmbServerConfiguration -EnableMultiChannel $false`), and copies run at about 90 MB/s. If
   they are slow again, `Get-NetTCPConnection -RemotePort 445` must show a LAN address.

## 5. Etiquette for shared machines

- **F-OP is a gaming PC first.** The guard enforces it; never bypass. Expect evening
  pauses and heat-driven overnight shutdowns — the queue absorbs both. If a result is
  deadline-sensitive, it doesn't belong on F-OP.
- **F-OP sleeps overnight; the server 1060 and the 4070 don't** (Mark 2026-12-06: "Fortnite-OP
  usually sleeps overnight. The other 2 GPUs don't sleep."). Plan no overnight work on F-OP and
  never wake it remotely. A job, deploy or fallback plan that needs F-OP at night waits for
  morning, and anything that starts F-OP work first checks it is reachable and waits (no
  error) if it isn't.
- **(Superseded 2026-12-06: the 4070 is now full-time and exclusive, §8.) The 4070 laptop is opportunistic.** Grab it when offered, stage what it needs,
  and design chains so its disappearance strands nothing (server-side waiter picks up
  whatever it pushed; unfinished work re-queues elsewhere).
- **The host laptop is the product oracle, not a worker.** Its Iris Xe numbers are
  the only real fps/floor measurements. Keep it free for that and for Mark's own
  labeling/review sessions.

## 6. Quick reference: a typical multi-arm experiment

1. Server builds the store(s) (checkpointed, skip-if-exists), publishes to the share.
2. 4070 pulls and trains arms sequentially; F-OP queue takes replicates/safety pairs.
3. Checkpoint waiter on the server installs each best.pt as it lands → that arm's
   instrument evals run on the 1060 immediately.
4. Big per-game dumps go wherever the clips are staged (4070 preferred).
5. CPU-heavy analysis on the 4070 (staged); light reads + compose_verdict on the
   server; product-floor checks on the host laptop; everything ntfys; the chain's
   status file is the single source of truth.
6. Arc closes → archive → working dirs disposable → CURRENT STATE updated.

## 7. Amendments (2026-07-26)

- **FORTNITE-OP has a REALLY fast CPU (Ryzen 7 5800X, 16 threads) — approved as a
  CPU-analysis node** (Mark 07-26). **FREE FOR PROCESSING ~through 2026-08-02 (Mark 07-26)** — no gaming contention expected; still verify nvidia-smi before GPU jobs: replay sweeps, composite scoring, fits may run there
  when the server CPU is the bottleneck. Gaming-first etiquette STILL applies to CPU
  work: check for a running game before heavy jobs. Cred: fortnite-op-training.xml.
  Setup needed on first use: uv missing under the training user. Drives: C: 24GB free (system, stay lean); **D: 'Games' SSD 222GB free = staging/work drive** (it's the gaming drive — keep >=100GB free); F: 'GameplayVideo' HDD 231GB free (bulk video staging, jared's recordings — leave headroom).
- Scheduled ONCE tasks fire at their nominal /ST time — create with a far-future /SD
  and trigger via /Run only (the 23:5x placeholder times re-fired everything at once,
  2026-07-25).
- PS-remoting sessions cannot reach SMB shares (double-hop); pushbacks run as local
  scheduled tasks or relay through the operator's box.
- Detector dumps are DECODE-bound (~20 min/chunk on 7680x2160 regardless of GPU tier);
  one dump per GPU (three CUDA contexts on 8 GB = zero throughput, measured).
- 4070 laptop 40-ep train measured 4h20m — ~2.5x the table's estimate; plan clocks
  accordingly.
- **blakley-laptop approved as a CPU-analysis node** (Mark 07-26) — verify reachability/
  creds on first contact (no credential file yet).
- **F-OP CERTIFIED as the CPU-analysis node on first contact (2026-07-27, EXP-OP-16):**
  the EXP-72 fixture reproduced to the digit; the full P0 chain (7 champion-chain
  replays + 3 scoreboards with nulls + referee) = **6 min wall** on the 5800X. No uv
  needed — the worker C:\Python313 env (torch/cv2/numpy) imports the whole
  ladder/scoreboard chain via PYTHONPATH to a git checkout. Staging pattern that works:
  server copies inputs to F:\test\opstage (F: is the shared drive), F-OP pulls with
  `net use` + EXPLICIT server credentials inside the session (explicit creds defeat the
  double-hop), results robocopy back the same way. Candidate DUMPS are ~15-25 MB/game
  (stride-4) — staging is trivial; the ~12 GB/game figure is CLIP staging only. The
  idle-Roblox zombie pattern seen again (0.05 cores over 5 s = nobody playing; measure
  CPU delta, never process presence).
- **BREADTH LANE APPROVED (Mark 07-26):** idle-GPU week = dump more GT-bearing games
  (benchmark-set games, iron 06.15 holdout) at hn4s4 + mgctrl provenance on F-OP + 1060
  in parallel with the CPU reads — widens composite coverage, W5 fit base, generality
  claims. Stage-then-run; one dump per GPU; server owns the chain.

## 8. JARED-LAPTOP as the primary GPU worker (2026-12-06)

Mark, 2026-12-06: "The 4070 laptop is online again - you have exclusive access to it,
full time". It is the primary GPU worker; FORTNITE-OP is overflow. Reached by PS remoting
as `training` (an admin), cred `%LOCALAPPDATA%\credentials\jared-laptop-training.xml`.

**Device.** Lenovo LOQ 15ARP9 (83JC), Ryzen 7 7435HS (16 threads), 15.7 GB RAM, RTX 4070
Laptop GPU 8 GB. `torch.cuda.get_device_name(0)` = `NVIDIA GeForce RTX 4070 Laptop GPU`,
capability 8.9, driver 591.66. Windows 11 Home 26200.9974, BIOS PQCN32WW. A gate or
experiment step that runs here declares the device string **and the Lenovo power mode**
(§8.4) before its results exist.

### 8.1 Layout (`C:\sc-worker`; the old `C:\soccer-cam-label` and `C:\soccer-cam-train` are untouched)

| Path | What |
|---|---|
| `code\<sha8>\` | The code: `git archive` of one commit, with a `REVISION` file holding the full sha. |
| `hare\` | Git checkout for Hare training (2026-12-23), updated with `git fetch` and `git checkout --detach <commit>`, with its own `.venv` from `uv sync --frozen --extra ml` (the shared `venv\` has no `onnx`, so it cannot export a model). Never edited there. |
| `venv\` | The GPU environment: the server's cleanlab venv pins exactly (102 packages: torch 2.14.1+cu126, onnxruntime-gpu 1.24.4, rfdetr 1.12.1, av 19.0.2), less `sam2` (an sdist that compiles here; propose with rfdetr never imports it). **Read-only to everyone**: 008c and BIF declare it. It has no pytest. |
| `venvs\<sha8>\` | Per-checkout test venvs: `UV_PROJECT_ENVIRONMENT=C:\sc-worker\venvs\<sha8>` + `uv sync --frozen --extra ml` in the checkout; delete when done. |
| `uvcache\` | The shared uv cache (`UV_CACHE_DIR`). uv is `C:\Users\training\.local\bin\uv.exe`. |
| `games\`, `inputs\` | Staged video (the two fit games, whole) and models, each copied with its sha256 checked. |
| `queue\`, `logs\`, `runner\`, `results\` | The job queue (§8.2). |
| `tools\` | Portable Git (`mingit\cmd\git.exe`, MinGit from the Git for Windows release, sha256 checked), `gpu_stage_bench.py`, Supabase CLI 3.5.0, portable Node 20.20.2, py-spy. |

ORT's CUDA provider finds cuDNN only through PATH: a job puts
`C:\sc-worker\venv\Lib\site-packages\torch\lib` first, or the session silently falls back to
the CPU (`gpu_stage_bench` refuses that).

### 8.2 Running GPU jobs

**Logs stream (standing rule, 2026-12-07).** A long job's logs and outputs must be readable while it runs. The runner sets `PYTHONUNBUFFERED=1` and `PYTHONIOENCODING=utf-8` for every job and passes the log files to the child as its own stdout/stderr handles (no PowerShell buffering). A job script must echo its status lines to stdout and tee any child's output (`2>&1 | ForEach-Object { Add-Content $log $_; Write-Output $_ }`), and a Python writer flushes per record and prints a progress line every N frames. An empty `<job>.log` 20 minutes into a run is a bug.

One scheduled task, `sc_queue_runner` (at startup, as `training`, whether or not anyone is
signed in), runs `training/worker/sc_worker/queue_runner.ps1`: name-ordered JSON jobs
`{"desc", "cmd"}` in `C:\sc-worker\queue\pending` (write `.tmp`, then rename), one at a time.
Exit 0 moves a job to `done`, anything else to `failed`, with a `.result.json` beside it.
A job found in `running` at startup (a reboot) goes to `failed` as "interrupted", never
re-run blind. Each job pushes its own results to `\\192.168.86.152\training\deploy\results\`
(the runner's logon reaches the share; a remoting session does not, the double hop). No
gaming guard: the laptop is ours. **No GPU job while `laptop-stack.lock` or
`laptop-run.lock` is held** (§8.3).

This queue is not the pipeline's `PipelineWorker`, but it is deployed the same one way,
never by hand: `deploy_worker.ps1 -Mode GateQueue -Machine JARED-LAPTOP -CredentialFile
"$env:LOCALAPPDATA\credentials\jared-laptop-training.xml"`. That copies
`training/worker/sc_worker/{queue_runner,docker_up}.ps1` to `C:\sc-worker\runner` (checking
sha256), registers `sc_queue_runner` (at startup) and `sc_docker_up` (no trigger), and
fails unless the runner logs a fresh START. It refuses while a job is running. Re-run it to
change either script; don't edit them on the laptop.

### 8.3 Docker stacks (TTT test stacks) and heavy test runs

Mark: "You can install docker on the laptop, that's fine, just don't auto-start it or the
containers". Installed 2026-12-06:
- **WSL 3.0.5.0**, from Microsoft (`wsl --install --no-distribution`).
- **Docker Desktop 4.101.0.247714**, from desktop.docker.com, signature valid for Docker Inc,
  installer sha256 a0b3689e…. Installed all-users with `--backend=wsl-2` and without
  `--always-run-service`. Docker's licence is free for small businesses (under 250
  employees and $10M revenue), which covers this.
- **Supabase CLI 3.5.0**, TTT CI's pin, from its GitHub release; sha256 9fde1963… matches
  the release checksums.
- Portable **Node 20.20.2**, from nodejs.org, SHA256-checked; added by a TTT worker.

Nothing starts on its own:
- `com.docker.service` is Manual; `AutoStart` is false in `settings-store.json`.
- The HKCU Run entry the installer added for `training` was removed.
- Jared's Run key has no Docker entry.
- The VM is capped in `C:\Users\training\.wslconfig`: 4 GB, 6 processors,
  `autoMemoryReclaim=gradual`.

A stack session (tested end to end with nobody signed in):
1. Take `_handoff/laptop-stack.lock` on Mark's PC (HEAVY-RUN-LOCK.md); no other laptop
   lock may be held. Check that the laptop has at least 6 GB available **before Docker
   starts**: its VM takes most of its 4 GB at once, so a check after start reads about
   4 GB. Abort if availability falls under 2 GB mid-run.
2. Ship the checkout by `git archive` to `C:\sc-worker\ttt\<sha>` (with `REVISION`).
3. `Start-ScheduledTask sc_docker_up` (runs `training/worker/sc_worker/docker_up.ps1`).
   Docker Desktop started from a remoting session dies with the session; started this
   way it stays up. It takes about 27 s cold, 3 s warm.
4. In every remoting call:
   - `$env:DOCKER_CONFIG='C:\sc-worker\docker-config'`
   - put `C:\sc-worker\docker-bin` and `C:\sc-worker\tools\supabase-3.5.0` first on PATH
   - take `...\Docker\Docker\resources\bin` off PATH.

   Why: the credential helpers there need a desktop logon, and without this an image pull
   fails with "A specified logon session does not exist". `docker-bin` holds only a
   `docker.exe` symlink.
5. Run `supabase start` / `db reset` from the checkout. Ports: API 54321, DB 54322,
   Studio 54323, Mailpit 54324, analytics 54327. The default images (8 GB) are cached.
6. Always end with `supabase stop --no-backup`, then `docker desktop stop`, then
   `wsl --shutdown` (without that, the VM keeps its RAM). Then release the lock.
   The CLI gives its containers `restart: unless-stopped`; `supabase stop` removes them.

**Beside GPU jobs** (Mark 2026-12-06: "You should be able to run GPU jobs on the 4070, even if
it's using some memory for docker"). Measured the same day:
- the default stack's containers take 2.0 GB; before the cap, the VM grew to 5.5 GB;
- Jared's signed-in session holds about 4 GB;
- 008c's propose takes up to 2.5 GB RSS and 8.6 threads.

So the GPU runner stops a job whose run leaves under 1 GB available for 15 s (§8.2), and a stack
stops itself under 2 GB. A stack beside a GPU job slows the job's CPU stages (EXP-DEV-9), so a
measurement says whether a stack was up. **Cleanup kills only your own processes:** the PIDs you
started, or processes whose path is under your own directory (`C:\sc-worker\ttt\`). Never kill by
name or by `C:\sc-worker\*`: on 2026-12-06 a cleanup by path killed a GPU job.

**Stack jobs.** A stack session can run unattended as a job, detached from any remoting session,
in a second queue that runs beside the GPU queue: `sc_stack_runner`, the same `queue_runner.ps1`
with `-Queue C:\sc-worker\ttt\queue -Logs C:\sc-worker\ttt\jobs -MinFreeGB 0` (the GPU runner's
memory guard is off here: killing a stack job's process tree would leave Docker running).
- Put the script in `C:\sc-worker\ttt\jobs\<name>.ps1`, then drop
  `C:\sc-worker\ttt\queue\pending\<name>.json` = `{"desc": "...", "cmd": "powershell -NoProfile
  -ExecutionPolicy Bypass -File C:\sc-worker\ttt\jobs\<name>.ps1"}` (write `.tmp`, then rename).
- The job runs as `training`; its stdout and stderr go to `C:\sc-worker\ttt\jobs\<name>.log` and
  `.log.err`. When it ends, the JSON moves to `done\` (exit 0) or `failed\`, with
  `<name>.result.json` (`rc`, `minutes`, `started`) beside it.
- Jobs in this queue run one at a time, in name order. The job takes `laptop-stack.lock`, starts
  Docker with `sc_docker_up`, checks the 6 GB itself, and always runs the stop recipe.

### 8.4 Power mode, updates, measurements

- **Power mode.** Lenovo GameZone smart-fan mode is read and set through WMI:
  `root\WMI` `LENOVO_GAMEZONE_DATA` `GetSmartFanMode` / `SetSmartFanMode`
  It read back 2 on 2026-12-06, before any change. In that mode the GPU hit its
  software power cap under load (median 52 W, max 94 W). Mark approved Performance mode
  on AC (2026-12-06). The mode numbers are confirmed by read-back when it is switched,
  and recorded here with the re-measurement.
- **Windows Update.**
  - All updates were installed 2026-12-06 (Mark: "You can install Windows updates and
    reboot the 4070 laptop"): KB5132061, .NET KB5127690, AMD, Lenovo and audio drivers,
    and Lenovo firmware. The NVIDIA driver stays at 591.66.
  - Then **paused until 2026-12-13 17:27 local** (22:27 UTC), through the same registry
    values Settings → "Pause for 1 week" writes. After that, updates can restart the
    laptop, so re-pause or plan around it before then.
- **Measured** (EXP-DEV-9): B's ONNX detection is CPU-bound here; propose at 008c's
  settings runs 0.60 s per frame (Balanced mode).

## 9. The server: GPU reservation and the labelling checkout (2026-12-23)

- **The server's GTX 1060 is reserved for one other job (Mark, 2026-12-23).** Run no GPU work there
  from any other session, and pass `CPUExecutionProvider` explicitly if something must run on that
  box. This overrides §2 until this line is removed.
  - **Exception until 2026-12-28 (Mark, 2026-12-25): the ball-finding experiments may use it,** through its queue `G:\pipeline_work\test\gpuq`, at below-normal priority.
    Nothing goes on C:, D: keeps 100 GB free and G: 15 GB, nothing on F: is deleted or overwritten, no restart.
  - Git is not on that queue's PATH: a job begins with `set "PATH=C:\Program Files\Git\cmd;%PATH%" && ...`. An environment on D: starts slowly while another program reads that disk (over 35 minutes before the first test ran on
    2026-12-25 with 9 MB/s of other reading); it is not a hang.
- **`G:\soccer-cam-annotation` runs the labelling server and stays an exact copy of `main`.** Update
  it with `git pull --ff-only`, then restart the `AnnotationServer` task if server code changed
  (pages under `training/static` need no restart). `git status` there must be empty: never add a
  page, a backup or review pictures by hand. A new page goes through a pull request. Answer sets and
  pictures go in the data folders listed in `LABELS.md`.
- It is a linked worktree of the main clone on that box. If it is ever moved, run
  `git worktree repair` inside it at once, or a later clean-up drops its link.
- Git is Git for Windows, `C:\Program Files\Git\cmd\git.exe`. Use the full path in a remote session
  until the server has restarted. The copy there before was 21 files without the https helper, which
  is why updates used to arrive as hand-carried bundles.
