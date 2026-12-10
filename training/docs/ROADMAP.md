# Training Pipeline Roadmap

Last updated: 2026-04-09 (Priorities 1–7); sections 4.5 and "Player Analytics" were added 2026-07

> **Checked 2026-11-28.** Priorities 1–7 below are the April 2026 tile/pack plan and "Current State" is
> out of date; `STATUS.md` and `DECISIONS.md` are the live record. A spot-check against the code: 2.3
> per-game manifests done (`training/data_prep/game_manifest.py`); 4.4 Sonnet QA done in a different
> shape (`training/tasks/sonnet_qa.py`); 6.1 root redirect done, to `annotate.html`; 7.4 partly done
> (robocopy at `training/pipeline/machine_manager.py:190-194`, `Copy-Item` still at `:156,179`); 3.1
> `hdd_lock.py` and 4.3 confidence backfill not built; 1.3 Reolink tiling superseded by the full-frame
> detector. Still open: 4.5 (game-phase audit) and the Player Analytics checkboxes. This file covers
> training only; work on the installable product is recorded in `DECISIONS.md` and the feature plans
> under `.claude/plans/`.

## Current State

- **82 games** in registry (53 trainable, 29 excluded)
- **29 games** tiled + labeled (13 Flash 2024, 11 Heat 2024, 5 camera-futsal excluded)
- **24 games** need tiling (8 Flash, 15 Heat, 1 Guest)
- **7 games** have .dav files only (need remux to .mp4 first)
- **1 game** is Reolink 7680x2160 (needs adapted tiling pipeline)
- Training set v3.1: 155K tiles, Flash only, 6 train + 1 val

## Video Inventory Reference

- **YouTube playlists**: WNY Flash 2013s, Hilton Heat 2012s, Guest, Flash BUF 2013s, Heat 2013s
- **RDYSL**: https://www.rdysl.com/standings?Y=2025;GAD=Boys:13:1 (Heat 2025 season, 36 games)
- **Game registry**: `F:/training_data/game_registry.json` (also `D:/training_data/`)
- **Camera types**: Dahua B180 (4096x1800 H264), Reolink (7680x2160 HEVC)

### Missing Games (known, not yet copied)
- 7/22/2025: Heat vs Fairport (away) -- Reolink recording, on camera SD card
- 6/30/2025: Heat vs Greece United (home, Parma) -- may be on Reolink camera
- 8/28/2025: Flash vs Team Challenger FC North (away) -- away game, may not have recording

---

## Priority 1: Data Foundation

### 1.1 Remux .dav Files to .mp4
**Games**: 7 Heat games with dav_only format (07.11 FF, 07.11 guest, 07.12, 07.13 x3, 07.14, 07.16)
**Plus**: Camera/2024.10.27 (Flash vs Rush home -- 6 .dav files of outdoor soccer!)
**Approach**: `ffmpeg -i input.dav -c copy output.mp4` (fast remux, no re-encoding)
**Effort**: ~30 min script + run

### 1.2 Tile All Untiled Games
**Games**: 24 trainable games need tiling
**Approach**: Tile directly to pack format (skip loose tiles):
- Decode frame with PyAV in memory
- Crop 21 tiles (7x3 grid, 640px) in memory
- JPEG-encode in memory
- Append to `{segment}.pack`, record in manifest
**Sequencing**: Stage 1 game at a time from F: -> D:/staging, ~30 min/game
**Total**: ~12 hours unattended

### 1.3 Reolink Tiling Pipeline
**Game**: flash__2026.03.21 (7680x2160 HEVC)
**Challenge**: Different resolution than Dahua. Need wider tile grid or resize.
**Options**:
- Resize to 4096x1152 and use same 7x3 grid (loses some detail)
- Use wider grid (e.g. 12x3 = 36 tiles per frame) at 640px
- Resize to 4096x1800 with padding (maintains compatibility)
**Decision needed**: Which approach preserves ball detection quality best

### 1.4 Copy Reolink Games from Camera
**Connect Reolink camera**, check for:
- 7/22/2025 Heat vs Fairport (away) at Center Park West
- 6/30/2025 Heat vs Greece United (home) at Parma

---

## Priority 2: Pack Integrity & DB Architecture

### 2.1 Fix Pack Job Failure (Issue 18)
Pack files for flash__2024.09.27 are 0 bytes but tiles table says packed.
**Fix**: Write to `{segment}.pack.tmp`, verify size, `os.rename()`, then commit DB.
Add `verify_pack_integrity()` and `repair_pack()` functions.
**File**: `training/data_prep/manifest.py`

### 2.2 DB Corruption Prevention (Issue 19)
**Fix**: Explicit `PRAGMA wal_checkpoint(TRUNCATE)` after heavy writes. Keep last 3 backups per game. Run `PRAGMA integrity_check` on open for small DBs.

### 2.3 Per-Game Manifests (Issue 1)
Split monolithic 2.5GB manifest.db into per-game DBs (~50MB each).
Tiny `manifest_registry.db` for cross-game queries.
**Migration**: Non-destructive -- split, dual-read mode, update consumers, then retire monolithic.

---

## Priority 3: HDD Performance

### 3.1 I/O Serialization (Issues 2, 15)
Cross-process file lock (`hdd_lock.py`) to prevent pack job + build_training_set + review from fighting for D: spindle.
**File**: New `training/data_prep/hdd_lock.py`

### 3.2 Faster Training Set Build (Issue 7)
Current: 2.7 hours for 155K tiles (random seeks in 60GB pack files).
**Fix**: Read entire segment packs into memory and slice. Skip packs with 0 selected tiles.
**Target**: < 30 minutes.
**File**: `training/data_prep/manifest_dataset.py`

---

## Priority 4: Labeling & QA

### 4.1 FORTNITE-OP Crash Fix (Issue 8)
Silent exits during labeling. **Fix**: Per-segment try/except, heartbeat logging every 500 frames, ONNX session recovery on inference errors. Orchestrator detects incomplete jobs and resubmits.
**Files**: `training/distributed/label_job.py`, `training/pipeline/orchestrator.py`

### 4.2 Camera Game Video Discovery (Issue 10)
Now resolved by game registry update -- all games have paths in registry.

### 4.3 Confidence Backfill (Issue 9)
977K labels have NULL confidence. Re-run ONNX inference at tile level, match by IoU, update confidence column. ~30-80 min on GPU.
**File**: New `training/data_prep/backfill_confidence.py`

### 4.4 Sonnet QA Integration (Issue 13)
QA system exists but isn't in the pipeline. Add `action_sonnet_qa()` to orchestrator between labeling and human review. Create `training/pipeline/sonnet_reviewer.py` for Claude API vision calls.

### 4.5 Game-phase (game_state) audit — ALL games (Mark 2026-07-21)
`active_play_ranges` (warm-up/HT/pre-&post filtering, used by dumps + the viewport-label builder) is only as good as each game's `game_state`. Fairport 2026.06.06 mislabels warm-up as `first_half` from frame 0 with a zero-length `pre_game` — so its viewport set was 194 warm-up frames (manually pruned; kickoff ~1:53). Audit every game's phase boundaries (kickoff / HT / second-half start / final whistle), correct the mislabels, so all downstream active-play filtering is trustworthy. Not urgent; Fairport specifically not worth a one-off fix.

---

## Priority 5: Training Diversity

### 5.1 Heat Game Inclusion (Issue 4)
Orchestrator needs team-aware game selection. Require at least 1 game per team.
**Prerequisite**: Heat games need tiling first (Priority 1.2).

### 5.2 Futsal Exclusion (Issue 5)
Now handled by `game_type` and `trainable` fields in registry. Add validation guard in `build_training_set()`.

### 5.3 ManifestDataset Server Validation (Issue 6)
Test on server GPU: instantiation, image loading, DataLoader with num_workers=2, 1-epoch dry run.
**Known fix needed**: `__getstate__`/`__setstate__` for pickle-safe multiprocessing.

---

## Priority 6: Review System

### 6.1 Root Redirect (Issue 11)
One-line fix: `annotation_server.py` redirect to `ball-verify.html`.

### 6.2 Broaden Review Candidates (Issue 12)
Support loose tile reading as fallback. Remove `confidence IS NOT NULL` filter.

---

## Priority 7: Infrastructure

### 7.1 Orchestrator Monitoring (Issue 3)
Add `/api/pipeline-status` endpoint to annotation server. Retry counters per action (max 3). NTFY alerts for machine offline > 15 min.

### 7.2 Network Training Prevention (Issue 14)
`assert_local_path()` guard in training scripts. Package training sets as tar before transfer.

### 7.3 Pipeline Automation (Issue 16)
Add orchestrator actions: `action_tile_untiled_games()`, `action_pack_unpacked_games()`, `action_generate_review()`, `action_ingest_reviews()`. Track per-game pipeline stage in state.

### 7.4 File Transfer Standardization (Issue 17)
Replace all Copy-Item with robocopy in `machine_manager.py`.

---

## Player Analytics via Person Detection (Future — Mark, 2026-07-18)

The ph1 person-head work produced reusable player-detection foundations (yolo26n sidecar corpus,
person channel in the detector, person centroids as framing fallback). Planned extension:

- [ ] Person boxes over full COLOR bands at dump time (multi_dump-style pass)
- [ ] Torso-region jersey-color descriptor per box -> per-game 2-3-way clustering
      (team A / team B / referee+keepers)
- [ ] Team-labeled player positions per frame -> possession estimates, per-team heatmaps,
      formation views (TTT coaching-platform features)
- Sequencing: ph1v2 validation -> person-channel selector feature -> color band plumbing
  (shared with the parked chroma/ball-encoding work — one color store serves both) -> jersey
  classification as the first analytics consumer.
- Sway measurement (2026-07-18, CORRECTED after Mark challenged the first pass): BASELINE sway is
  sub-pixel (Spencerport 0.63 px median; windy-game mid-segments similar) BUT gusts are episodic
  and ROLL-dominated — audio-guided sampling of the windy 06.06 Fairport game found peak windows
  with 10-13 px single-frame shifts on the BAND EDGES (L 12.8 / R 10.2 vs center 4.2 = mast
  twist), i.e. multi-ball-diameter diff halos exactly where far-corner balls live. First
  unsampled center-patch pass missed both effects — episodic phenomena need signal-guided
  sampling. Exposure fraction (frames affected) being quantified; if material, the cheap fix is
  per-tile phase-correlate alignment of the 3-frame window (not the full stabilize-step port).
  Wind blur (intra-exposure) still unmeasured.

## Game-event detector (Future — Mark, 2026-12-10)

- [ ] Extend the game-phase detector to identify game events: goals, goal kicks, punts, corner
      kicks, throw-ins, free kicks, kickoffs and shots on goal. Mark: "Ideally, we would improve
      the game phase detector to be able to identify goals, goal kicks, punts, corner kicks,
      throw-ins, free kicks, kickoffs, shots on goal, etc - that would come out of the
      understanding of the rules and states of the game. For now, we are just trying to find
      and follow the ball". It builds on the ball states and zone priors of
      `BALL_IN_FRAME_DESIGN.md` (rolling, flying, held, out of play; restart places; keeper
      launch). It is not part of the ball-in-frame work.

## Video Inventory System (Future)

Build `training/data_prep/video_inventory.py`:
- Persistent inventory at `D:/training_data/video_inventory.json`
- Auto-scan all F: directories
- Cross-reference with YouTube playlists via yt-dlp
- Auto-classify by resolution/codec
- Track processing status (tiled, packed, labeled, reviewed)
- `update_inventory()` for ongoing maintenance as new games are added
