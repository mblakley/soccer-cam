# FLEET.md — machine roles and orchestration

*Created 2026-07-24 at the Virtual Operator arc kickoff (from Mark's kickoff brief §6, plus
the same-day CPU amendment). Every rule here was paid for by an incident in the prior arcs.
Roles and patterns are stable; verify specific paths/task names/guard versions against the
machines on first contact — this doc describes roles and patterns, not live state.*

## 1. The fleet at a glance

| Machine | GPU / compute | Role | Availability | Data locality |
|---|---|---|---|---|
| **Server** (GPU training server) | GTX 1060 6GB; **slow/low-spec CPU** | Always-on anchor: orchestration + chain ownership, instrument evals/dumps, data home | 24/7 (the reliable box) | F:\ game archives + eval-game video; G:\ballresearch analysis outputs; F:\archive\ |
| **4070 laptop** (jared-laptop) | RTX 4070 8GB; **fast CPU** | Fastest trainer (~4–5× the 1060); big-dump node when clips are staged; **CPU-heavy batch analysis node** (amendment, Mark 2026-07-24) | **Opportunistic** — it's a laptop; may leave the network | Local staging dir (~12 GB/game for dumps); pulls stores/code from the share |
| **FORTNITE-OP** | RTX 3060 Ti 8GB | Guarded overflow trainer: queue-fed, yields to gaming | **Weekdays 07:00-14:30 only**; weekends: single jobs of at most ~60 min (Mark 2026-12-06, see §8). Interruptible (gaming, off at night) | Stores must be STAGED to local disk before jobs run |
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

## 5. Etiquette for shared machines

- **F-OP is a gaming PC first.** The guard enforces it; never bypass. Expect evening
  pauses and heat-driven overnight shutdowns — the queue absorbs both. If a result is
  deadline-sensitive, it doesn't belong on F-OP.
- **The 4070 laptop is opportunistic.** Grab it when offered, stage what it needs,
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

## 8. Amendments (2026-12-06): FORTNITE-OP's window, and the guard as it really is

- **Availability (Mark 2026-12-06):** the 3060 Ti may be used **weekdays 07:00-14:30**.
  On weekends it "gets used a lot": only **single short jobs (a few minutes, at most about an
  hour)**, started only when the estimate fits. Gaming always wins inside the window too.
- **Only window-sized jobs (Mark 2026-12-06):** "this computer would be good for smaller runs
  that can fit into the time window." A job must start and finish inside one window, allowing
  for gaming pauses. Long work qualifies only if it splits into independent window-sized
  chunks, each written and verified on its own, so nothing straddles 14:30. Good fits:
  per-segment detector runs, single-segment candidate dumps, small evals, short training or
  fine-tune jobs, CPU-heavy analysis. Multi-day runs do not belong here.
- **Enforcing the window is the job's job.** The guard has no clock. A job's wrapper refuses
  to start outside the window (or when its estimate would end after 14:30, or after 60 min on
  a weekend), and kills itself at the deadline. A killed chunk leaves no result and is redone
  from scratch, never resumed into. The first such wrapper is `guardjob_bseg.ps1` (B per
  segment, below); it estimates from a measured rate with a 1.3 margin and hard-fails on the
  window, the D: floor, the ONNX provider (CUDA must load) and the decoded frame count.
- **The task system (checked 2026-12-06):** `D:\ph1\game_guard.ps1`, scheduled task
  `Ph1GameGuard`, starts at the console user's logon (with `Ph1PresenceBeacon`). It is
  both the yield guard and the dispatcher:
  - Queue: `\\<server>\training\deploy\queue\{pending,running,done,failed}` (server
    `D:\training_data\deploy\queue`). Jobs are JSON `{desc, cmd, resume_cmd}`, taken FIFO by
    name. `cmd` runs in the console user's session (that user's SMB access, not the training
    account's).
  - Yield: a game process on the GPU (nvidia-smi) kills every process whose command line
    matches `ph1_train_launcher|train_v4_heatmap|guardjob_` and returns the job to
    pending as `resume_cmd`. **A job must carry `guardjob_` in its command lines** (wrapper
    name, and a work-dir path for the python child) or the guard cannot stop it.
  - Dispatch waits 5 game-free minutes. A job counts as finished when its processes are gone;
    the guard does not read exit codes, so the wrapper writes its own status file.
  - The box is off overnight and boots about 06:50-07:00 (guard.log), so the window starts
    when the guard does.
- **Guard fix (2026-12-06, Mark approved):** the guard counted Epic's overlay
  (`EOSOverlayRenderer-Win64-Shipping`, started with the launcher at logon, resident on the
  GPU, installed under `\Epic Games\`) as a game. From 2026-10-14 to 2026-12-04 it read
  "game running" on nearly 100% of weekday 07:00-14:30 polls, so it never dispatched. One
  day was the same for `CrosshairX`, a crosshair overlay. Both are now in `$GAME_EXCLUDE`;
  nothing else changed (`game_guard.ps1.bak_20261206` kept). Real play is still caught by
  the game's own process (`FortniteClient-Win64-Shipping`, the game list, the path rule).
  Verified live: after the restart the guard reads "game-free cooldown" with the overlay up,
  and still catches Roblox.
- **Machine state (2026-12-06):** C: 16 GB free (stay lean), D: 200 GB (keep >= 100 GB),
  F: 255 GB (bulk video staging, `F:\opclips\<game>`). `C:\Python313` has torch 2.11+cu126
  and **both** onnxruntime-gpu 1.24.4 and onnxruntime-directml 1.24.4; the import resolves
  to the GPU build (TensorRT, CUDA, CPU providers). cuDNN comes from torch's `lib` folder,
  which jobs put on PATH. **uv 0.11.6 is installed** (the 07-26 "uv missing" note is stale).
  The July checkouts (`D:\opstage\repo`, `D:\ph1\repo`) are single-branch clones and are
  not used; `D:\opstage\repo_bif` is a clone pinned by SHA.
- **Staging that works from a remoting session:** `net use \\<server>\video` with the server
  account's credentials passed into the session, `robocopy`, then sha256 on both ends.
  Files that live on the server's G: are first copied to `F:\test\opstage\...` on the server
  (the video share is its F:).
- **B per segment (ball-in-frame development benchmark, design PR #282 §6):** B's
  four development-game runs (about 71 GPU-h estimated on the 1060) run here as per-segment
  chunks: each recording segment (about 5,900 frames, 5 min) through the product
  `ball_detect` step at one frame in four, from `experiment/clean-ball-labels` pinned at
  e6373245. Every segment's frame count is a multiple of 4, so per-segment grids are the
  whole-game grid (global frame id = segment offset + local index). Each segment writes
  `detections.json` plus a provenance sidecar (game and game.json hash; segment, offset,
  frames and input hash; B.onnx and checkpoint hashes; the training-record digest and
  whether the game was in B's training; commit; full step config; the session's actual
  providers and onnxruntime version; held-out digest; detections hash; `complete` last).
  Results go to the server's `G:\ballresearch\bif\b_dev\<game_id>\` with a sha check.
  These are candidates, never training targets.
  - **Follow-up, owned by the design:** per-segment files must be merged into one global
    candidate set per half before `ball_select` / `plan_camera` read them; that merge step
    does not exist yet.
- **Calibration (2026-12-06, timing only): not measured yet.** The first attempt (a 2-minute
  stream-copied clip of a Lakefront SC Sullivan 06.06 segment, 595 detected frames, estimated
  37 min so within the weekend limit) started at 14:09 on a Sunday with CUDA loaded and B
  tiling the band into 45 tiles of 512 px. Roblox became active 40 s later and the guard
  killed and requeued it, as designed. The job was then held off the queue so it would not
  restart into the same game session; it reruns in the next weekday window. The s/frame
  figure goes here when measured.
