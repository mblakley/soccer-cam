# Decision Log

Append-only. Never delete entries — if a decision is reversed, add a new entry explaining why.

*2026-12-04: ball-detection experiment ids throughout this log use the `EXP-BALL-` prefix, and
third-party detector file names use the generic `ball_detector` name. Text-only rename; no entry's
content or decision changed.*


## 2026-12-07: Detector B does not ship until the black share and the pan limits are fixed; render bars are 5% black and 15 °/s tilt (Mark)

**Decision (Mark, 2026-12-07, relayed by the Orchestrator).**
- **(1)** Detector B (B_selB) is not shipped before the render's black-share and pan-limit issues
  are fixed, whatever the release-gate verdict says. This makes the recommendation in
  EXPERIMENTS "The B verdict, both branches" binding. That recommendation was "release only after
  the S8 black share is fixed and he has seen the render side by side". Per the render finding in
  EXPERIMENTS, the black wedges come from the yaw limits (field lateral extent plus 8 degrees,
  clamped to half the source HFOV) reaching +-90 degrees.
- **(2)** The render pass/fail bars are accepted as declared in EXP-BALL-82's must-hold table:
  - black at most **5%** of the output frame, on every frame;
  - tilt at most **15 °/s**.
  The other absolute limits in that table are unchanged.
- **Open:** the trade-off between iGPU (Iris Xe) speed and in-frame share stays open until E9 has
  data.

**Not changed.** The release gate's verdict procedure and its 0.90 pooled in-frame bar
(DECISIONS 2026-12-05 (e)) are untouched. This entry gates shipping, not the gate's reading.

## 2026-12-06: Tile recipes are chosen on development games; the gate is read once, for the finalist (Orchestrator, EXP-BALL-82 review)

**Decision.** The detection-cost recipe (tracked tiles, proposal passes, band routing, stride) is
chosen and frozen on the development benchmark's deciding games, by EXP-BALL-82's E9 (the
ball-in-frame design's E9). It is never chosen on a gate game: no shortlist, adopt rule, setting
or veto reads Spencerport gold 2 05.31, Niagara Falls 07.12 or Chili Vortex 07.06. The gate is
read once, for the frozen finalist, its shipping configuration included.
- This holds whether or not B_selB passes the gate.
- It supersedes the gate-game choice in EXP-BALL-81 steps 4 to 6 (choose on Spencerport, confirm
  on Niagara Falls and Chili Vortex) and in EXP-BALL-75's adopt rule.
- DECISIONS 2026-12-05 (e) stands: what ships must score 0.90 pooled in frame on the gate's truth
  sets. Its configuration now comes from E9, not from a choice made on those sets.

**Why.** The review of EXP-BALL-82 (r1, NO-GO) found that on a B pass, EXP-BALL-81 and
EXP-BALL-75 would let gate truth choose the shipping recipe. A recipe chosen on the gate games
leaves no unspent gate for the finalist. The ball-in-frame design already rules that "E9 chooses
nothing on a gate game"; this makes that rule program-wide.

**Consequence.** A passing B_selB ships a tiled, overnight-speed configuration only after E9 has
chosen it on development games.

## 2026-12-06: The release gate runs on current main; its chains are kept if main detects the same

**Decision.** The release gate's code (verdict binding, selector, clean-label exclusions) is
applied to current main (Mark: "Rebase it asap"), so the score comes from the code that ships. B's
gate chains already ran on the three held-out games with the pipeline steps as of the reviewed
gate commit (73173e03). They are kept, not re-run, if main's ball_detect gives the same candidates
byte for byte on the same GPU (EXPERIMENTS: EXP-GATE-EQ-1). Otherwise every half is re-made on
main's steps, each half wholly on one declared device.

**Why.** main's changes to the steps the score uses are a decode thread, BGR conversion only for
frames the detector reads, reporting where the model runs, and disabled ONNX Runtime telemetry; the
selector, tracker, camera planner and plan_camera are unchanged. Re-running every chain to confirm
that would cost GPU days; a byte comparison on a sample on the same device settles it in minutes.

**What differs from 73173e03 besides main's own code.**
- The tools main removed stay removed (reference-label queues, benchmarks, mining, selector
  recipes), with their tests.
- `data_prep/reference_label_dataset.py` is `data_prep/label_sets.py`, and
  `cli/build_reference_label_dataset.py` is `cli/build_label_crops.py`.
- The field-outline model trains on human-set polygons (main) and is no longer refused.
- The box detector says which frames it reads, as main's detector protocol requires.
- `eval_detector` no longer prints reference-model rows.

## 2026-12-06: The detection-mask margin A/B (EXP-MASK-1) is held until after the release score

**Decision.** EXP-MASK-1's training run (control mask vs a one-ball-diameter margin) stays held.
It is not dropped. It runs only after the current gate chains finish and B_selB's release score
is taken.

**Why.**
- It is not on B_selB's path, and the release score comes first.
- Its crop stores were built on 12-04, before the 22-target exclusion ruling, and carry no
  exclusion record. They are not used. Both are rebuilt with the current crop builder, which
  applies the exclusions and records its lineage, then the run is independently reviewed before
  training, like all training work.

**Gate integrity.** Its arms may be scored on Spencerport, Niagara and Chili for information
only. No mask margin or mask setting chosen from those games' results feeds a release candidate.

## 2026-12-05: ball_detect processes camera files with missing timing, and records how much was estimated

**Context.** Damaged camera recordings are normal in this product: a frame can arrive with no
presentation time, and a stream can report no frame rate. `ball_detect` has always filled these
in (a frame's index over the frame rate; 20 fps when the stream has none), silently. The
project rule that automated chains hard-fail rather than warn was written for training and gate
chains.

**Decision (made overnight by the orchestrating session; Mark to review).** Keep the fallback
for customers' recordings. A hard failure would cost a camera manager the whole game over one
missing timestamp. But the fallback is no longer silent:
- `ball_detect` logs a warning;
- the candidates artifact records `timing: {fps_assumed, frames_with_estimated_time}`.

A training or gate consumer can read that and refuse the artifact. Rule 7 still applies to those
chains: they decide, the product step doesn't.

**How to apply.** Product steps that meet damaged input degrade and record what they estimated.
Automated training and gate chains check those records and hard-fail when they cannot accept
them: `training/cli/run_pipeline_chain.py` refuses candidates with estimated timing, or with no
timing record, unless run with `--accept-estimated-timing`. A video with no frames at all is not
damage to work around: `ball_detect` fails on it. The chain checks the candidates it reuses with `--start-at` too, and
refuses an empty, incomplete or missing timing record.

## 2026-12-05: ball_detect decodes ahead only when inference runs on a GPU

**Context.** `ball_detect` can now decode on its own thread with the decoder's frame threads,
ahead of detection. That is faster but takes more of the camera manager's PC. Measured on a
16-thread laptop (i7-1270P, Iris Xe), 8K HEVC, 200 frames at stride 4, with a 10 ms timer in a
separate process as the "PC stays usable" measure (median / 99th percentile lateness):
- **GPU inference (DirectML, native band):** decoding ahead with 8 threads, 4.7 s per detected
  frame, 0.5 / 11.5 ms; with 4 threads, 5.0 s, 0.5 / 20.5 ms. Idle: 0.6 / 12 ms. Decode alone
  runs 18.7 fps with 8 threads, 10.6 with 4 and 8.8 serially, and it becomes the ceiling once
  inference is fast.
- **CPU inference (1920-wide band):** decoding ahead was 1.2-1.4x faster end to end (113-147 s
  against 135-175 s), but put the median at about 27 ms (5 runs, 4 and 8 threads alike),
  against 0.7-12 ms for the serial loop (3 runs). The model fills every core; decoding ahead
  fills the gaps the serial loop left for other apps. The 99th percentile (70-160 ms) is the
  model's and was there before.

**Decision (made overnight by the orchestrating session; Mark to review).** When the session's
first provider is a GPU provider, decode ahead with 8 frame threads (at most one per core). On
the CPU, keep the serial decode and the decoder's default threading, so CPU users see no change
in how responsive their PC is. Both convert only the frames the detector reads. The step's
`decode_threads` setting (0 = automatic) forces decoding ahead with that many threads on any
provider. The choice is made once per video, from the session's providers: a GPU session that
falls back to the CPU during the run keeps decoding ahead for that video. Its detections are the
same and the fallback is already reported to the camera manager; switching decoders mid-stream
would not be safe.

The decode thread owns its file end to end: it opens the video itself and closes it in its own
`finally`; nothing else ever closes it. Stopping it sets a stop flag, drops the queued frames and
waits up to 30 s for the current read. If that read has stalled, closing logs it and moves on, and
the thread closes its file when the read returns. A decoder dropped without being closed is only
told to stop; garbage collection never waits for it. So a failed step can be retried, opening a
second decoder, while a stalled one is still finishing its read. That is accepted: the two are
separate read-only containers.

Two known limitations, accepted because neither is worse than the serial decode before this
change:
- A `KeyboardInterrupt` caught and kept alive inside the process before the decoder is closed
  keeps the decode thread waiting for room in its queue, holding the file open, until the
  no-progress bound (30 minutes, far longer than any one detection). It then closes its file and
  stops, and the caller learns why. In the service an interrupt ends the process.
- A read that stalls inside the decoder blocks, as the serial decode's read did. Closing waits
  at most 30 s for it and moves on; the thread closes its file once the read returns. Whether CPU users should get the 1.2-1.4x, with the step at below-normal priority to
keep the PC responsive (a game then takes 2.5-5.5x longer on a busy PC), is Mark's call,
proposed separately.

## 2026-12-05: Signing keys and worker capabilities come from the release

**Context.** `save_config` writes every default to `config.ini`. That froze `[TTT]
plugin_signing_public_keys`, the trust anchors for signed plugins and licensed models, and `[NODE]
capabilities` on every install. A key rotation never reached existing installs, so their
licences and plugins failed verification after the old key was retired. Worse, removing a
compromised key left it trusted everywhere. A new worker capability was never advertised.

**Decided:**
- The release owns these: `RELEASE_SIGNING_PUBLIC_KEYS` and `RELEASE_NODE_CAPABILITIES` in
  `utils/config.py`, read from the code and never written to `config.ini`.
- `[TTT] plugin_signing_public_keys` now holds only extra keys an operator adds (normally empty).
  Consumers use `TTTConfig.trusted_signing_keys()` (release keys plus extras). There is no way to
  replace the release keys from config: nothing needs it, and a config that can drop a release
  key could also keep a revoked one.
  Loading drops any extra that is a release key, a retired key (`RETIRED_SIGNING_PUBLIC_KEYS`) or
  not a 64-character hex key, so no saved copy can outlive a revocation. That holds even for a file
  saved before it was migrated.
- `[NODE] capabilities` empty means everything the release supports
  (`NodeConfig.advertised_capabilities()`). A list narrows it, and is always intersected with what
  the release has. A list naming everything collapses to empty.
- Config migration v6 drops the frozen default key and keeps any other well-formed string keys.
  It empties a capabilities list equal to the old default, and turns an explicitly empty one into
  `combine, trim`, which is what empty meant before.

---

## 2026-12-05: Setup checks a connected channel can keep a full game, whichever client connected it

**Context.** The setup wizard already held a channel that was capped at 15 minutes until it was
verified, but only on the own-client path. A channel connected with the bundled client went
straight to Continue. YouTube accepts a longer upload to such a channel and deletes it afterwards,
so every game would be lost. The own-client steps also left the consent screen in *Testing*.
In that state Google ends the sign-in after 7 days and uploads stop.

**Decided:**
- Once the bundled-client path is connected and has its quota project, it reads the channel's
  long-upload status. It shows the same verification hold (`_unverified_channel_body`) until
  the status is `allowed`. An unknown status does not block, the same as the own-client path.
- The own-client steps tell people to publish the consent screen to *In production*. They say
  what Google asks for first and how to get past the unverified-app warning, matching the
  2026-11-27 run recorded in the YouTube own-quota plan.

---

## CURRENT STATE (maintained in place — the ONE exception to append-only; history below is immutable)

*Last maintained: 2026-07-24, post-verdict (EXP-BALL-72). Tomorrow starts HERE, not from (h)–(s).*

- **PHASE 2 VERDICT (EXP-BALL-72): champions UNCHANGED (hn4 + v7); DETECTOR ARC CLOSED.**
  mg_geo/mg_norm vetoed at the detector tier (FAIR decisive regressions, (j)) and not
  adopted at the viewport tier (arm parity, no win). The (r).2 SURPRISING branch fired:
  the tracker absorbs size-conditioning damage that destroys argmax — (k).2 divergence
  measured, veto formal, pipeline robust. Fairprobe = branch (q)(b): no channel revisit
  before the ray-geometry fix certifies.
- **THE ONE BUG CLASS (mechanism appendix):** trace-interpolated size expectation through a
  curved projection — structurally wavy interior (SPC ±35%, Pittsford 1.5–2.8 bow, FAIR
  2.54 @ yaw), one class behind five anomalies. Factorization SUPPORTED: shared bow curve x
  per-game scalar (+ yaw phase). Fix: interim curve+scalar (days) → RAY-GEOMETRY expectation
  (durable); certification = SPC + FAIR-scale-error fixture + Pittsford. Ratio is a
  DISCREPANCY ALARM, never a polygon gate ((n)); guards HARD-FAIL in chains ((j).3).
- **DAY-ONE ORDER (07-25, fresh):** 1) stoppage-HOLD planner state (task #20; 56% of div
  frames; zero-click eval banked). 2) ray-geometry fix + interim curve/scalar (task #19
  triple context). 3) **Dahua-refresh retrain of the product detector (task #21, promoted
  07-25): measured ~+0.19 expected on the adversarial Pittsford set (ctrl 0.630 vs champion
  0.452 capture@600, arm-independent data effect); viewport consumer = Dahua-holdout capture;
  gate = primary-family viewport NON-REGRESSION (frozen GT v1) + Pittsford confirmation.**
  mg_norm's suggestive 28v22 edge is read ONLY after seed-2's noise band, as bound (#12).
- **POWER (07-25, replaces the void row):** SPC-18k detector rows = WEAK nulls (9 events;
  block power ~0 at all Δ). PIT-viewport = the POWERED instrument (142 events; ≥97% at
  Δ≥0.10 block, 100% diffuse). Pattern-4 claims cite the viewport tier; detector-tier
  event enrichment is the fix if a detector null must ever stand alone.
- **Champions:** detector hn4 (far-CEILING 0.965), selector v7. **Cross-camera reality:
  the app's camera framing beats our champion's viewport on the Dahua holdout failure-mode set (0.759 vs 0.542) —
  Dahua transfer is open; Dahua training data closes most of it (arm ctrl 0.644).**
- **VIEWPORT MATCH IS THE OBJECTIVE (07-24 (k)).** Detector rows VETO, never PROMOTE;
  decisive detector-vs-viewport conflicts → viewport wins + EXPERIMENTS entry; every lever
  names its viewport consumer; labeling economy favors viewport coverage. Detector rows are
  DIAGNOSTIC (stage attribution). **(j)-recalibration (07-25): the tracker measurably
  absorbs 1.7–2.8x ruler damage — a detector veto FORCES the viewport check; it is not
  itself evidence of product damage.**
- **Gates (G1):** ceiling + product VIEWPORT capture vs the app's framing (frozen GT v1). Argmax =
  directional color only. Every size-conditioned number cites its instrument's RULER RATIO.
- **Noise protocol:** event-level sign test (gap=64) + exact sign-flip permutation (dual
  rule, referee @ 4a0d63e (now 3b6dee6)) + event-bootstrap CIs. Block-power row is VOID (was @IRON-18k);
  re-measure @SPC-18k via power_sim before any powered-null claim.
- **Eval instruments:** SPC-18k (primary) / SPC-134 (stress) / FAIR-6k^ (static-distractor
  robustness + #19 certification) / IRON-18k* (golden-hour stress, non-decisive) /
  Pittsford-human 650-view GT (banked, reusable zero-click for planner levers).
- **Ops:** 4070 = training + eval-dump node (stage eval-game clips ~35 GB first); server
  1060 = evals/dumps; F-OP = guard queue when free. Everything Phase 2 archived to
  F:\archive\geodet_phase2 (150k files, 31 GB incl. stores + F-OP ph1 runs + laptop logs).
  Scheduled-task launchers everywhere (WinRM teardown kills Start-Process children).
- **Deployment reality:** fleet LOO-NN median 0.42; COVERAGE is the lever; uncovered axis =
  OPERATOR diversity — venue-local gains are readable against the self-covering fleet ((q)).
- **Near ball:** tracker-dynamics problem; state-dependent miss-entry cost sweep is the
  lever, now joined by stoppage-HOLD as the same state machine's product face.
- **SPC-134 is a STRESS instrument, not a thermometer:** 102/134 rows are HARD-adversarial —
  its absolute levels were never product levels. This retroactively explains the
  dire-looking argmax history and the viewport/detector metric divergence. Every historical
  absolute number inherits this caveat; product levels come from viewport capture and
  normal-strata rows.
- **Protocol lives in TOOLING:** the read protocol is now the project's largest artifact and
  only pays while cheap to follow — `compose_verdict.py` emits the full instrument table +
  hierarchy walk automatically, so compliance is the default path. **A verdict that takes
  longer to read than to run is a protocol bug.**
- **Labeling:** Mark's clicks are the SCARCEST resource — budgeted asks only (consumer + est.
  clicks + per-click justification), exchange-rate logged. **Measured rate: ~1,800 clicks
  decided EVERY verdict since EXP-BALL-46 while GPU runs mostly returned noise — labels
  outrank GPU as the marginal spend until LABELING_LOG says otherwise.** Seeding rules:
  confirm-not-draw for TRAINING labels; **union-seed + provenance-blind + unseeded cold
  audit for EVAL GT** (champion-only seeding would bake the champion's failure modes into
  the GT that judges it). Priority: Pittsford Dahua set → event-spreading tail queues →
  near-scramble viewport labels. Aerial: DEFERRED (no consumer experiment).
- **Person channel (next attempt):** FROZEN-BACKBONE head on hn4 (sidecar labels; head ±
  last decoder stage unfrozen) — ball channel byte-identical by construction, no re-gate,
  one model, no iGPU cost. Joint co-training (λ-sweep) is the FALLBACK only if frozen-head
  person quality is insufficient (EXP-BALL-70: ph1v2's far-ordering damage is the only
  CI-separated harm on record).

---

## 2026-12-05: A standalone first recording gets through without hand edits

**Context.** On a standalone install (no Team Tech Tools and no scheduled game), a first test
recording stopped twice. With no playlist configured, the upload waited for a playlist name for
ever, and setup never asks for one. With no game, the recording waited at `combined` until
someone wrote `match_info.ini` by hand. Status showed raw statuses (`ball_tracking_complete`), and
visibility was a free-text field.

**Decided:**
- A playlist is optional. The upload waits only while a playlist question sent to the phone (NTFY)
  is open, and for at most 24 hours (`PLAYLIST_QUESTION_WAIT`). Otherwise it uploads without a
  playlist. A question that could not be sent counts as not open: nobody can answer it, and a
  game on YouTube without a playlist beats one that never uploads.
- Status gives a recording waiting for game details a **Process as a test** button. It fills the
  blank (or Unknown) details with Camera Test vs Practice at Home from 00:00, keeps anything
  already set, and resumes the recording. It is not offered where a Team Tech Tools schedule
  choice is required.
- Status shows each group status in words (`GROUP_STATUS_LABELS`), with the raw status as a
  tooltip. Settings offers `privacy_status` and `team_game_privacy` as a choice of Private,
  Unlisted or Public.
- The getting-started guide names both files (`-raw.mp4` is the Full field view) and points to the
  test button instead of `match_info.ini`.

---

## 2026-12-05: Team games upload as Unlisted; everything else keeps its visibility

**Context.** Every full-game upload used the install's single `[YOUTUBE] privacy_status`, which
is Private by default. A recording linked to a scheduled game of the camera's team was therefore
published to the game page, but teammates who don't own the channel could not play either view. A
fresh install offered no way to change this short of editing the setting by hand. `save_config`
writes every default to disk, so an existing `private` can't be told apart from a deliberate one.

**Decided** (Mark, 2026-12-05):
- New `[YOUTUBE] team_game_privacy`, Unlisted by default. Both views of a recording use it only
  when the recording sink confirms the recording is registered and bound to a scheduled game for
  the team it was registered to, at the current endpoint (`IRecordingSink.team_game`, which runs
  after `prepare_publication` pins the game). Every other upload keeps `privacy_status`:
  standalone installs, recordings matched to a game only by time, and anything not shared. Goal
  clips keep their own team opt-in. Visibility follows the game the recording is published to: a
  recording pinned to a game of a team the install has since left still goes to that team's game
  page, so it stays shared with that team.
- Signing in handles the setup. The wizard's Team Tech Tools step explains that team games
  upload as Unlisted and that anyone with the link can watch.
- Upgrade: installs already signed in switch to Unlisted for team games. Config migration v5
  writes `team_game_privacy = unlisted` once. Where TTT is enabled it also sets
  `team_game_notice = pending`, which shows a one-time dashboard notice once YouTube uploads are on
  (then or later). The wizard copy and the notice describe the visibility actually set.
  The schema version records that it ran, so a later choice in Settings sticks. Videos already on
  YouTube keep their visibility; nothing changes them.

---

## 2026-12-05: A failed processing run still publishes the full-field video

**Context.** When a processing step failed (for example, a recording with too few visible field
keypoints), the group stopped at `pipeline_failed`. Only a complete run queued the upload, so the
full-field video, which needs no processing, never reached YouTube or the game page. To get it out,
someone had to disable tracking and restart the recording by hand.

**Decided.**
- A failed run queues the ordinary upload. While the group is `pipeline_failed`,
  `pipeline_cancelled` or `pipeline_queued_reprocess`, or a run is in progress, the upload sends
  only the full-field video. It never sends a file at the processed path, which may be a partial
  render. The full-field video is published on its own.
- The group keeps its status. The failure stays visible with its step and error, **Restart from**
  stays available, and the archive step (which takes only `complete` groups) keeps the source. A
  YouTube block or a still-processing answer for that video is shown beside the status and does not
  replace it.
- A successful retry uploads only the processed video, publishes both views (the receiving side
  keeps the existing full-field view), and completes the group. A retry that finishes during the
  full-field upload is picked up when that upload ends.
- "Tracked is ready" also needs a pipeline state file with no failed step, so **Restart from
  Upload** on a failed run uploads only the full-field video. That restart now leaves the group at
  `pipeline_failed`.
- Writers that may now overlap (a retry finishing during an hour-long full-field upload) do not
  overwrite each other. The pipeline's and the restart's status writes hold the `state.json` lock.
  The upload changes a status only if it is still the one the upload read
  (`DirectoryState.replace_status`). In full-field-only mode it records a YouTube answer as a
  message only. A group whose retry started during an upload is not completed or archived.
- Recovery queues a failed group until its full-field video is published (`full_field_published`),
  not just uploaded. A stop between YouTube's "it plays" and the publication still publishes it.
- A missing, empty or unreadable full-field file fails the upload with what to do (restart from
  Trim), on the step report and on Status. The check opens the file and does not decode it, so
  damaged packets inside a readable file still upload.
- We did not use the alternative of producing a centred "tracked" video from a no-field
  recording. That alternative would hide the failure and present a view that tracks nothing.

---

## 2026-12-04: One check-in replaces the heartbeat; Team Tech Tools is asked only when something changed

**Context.** An idle install polled Team Tech Tools' API about 1,100 times an hour (heartbeat,
camera status, pending commands, machine cameras, every work queue, the schedule). Each call
wakes a server function, and its start-up cost dominates. Mark: "I want to minimize cost as
long as possible"; "I don't want any costs until I'm making money." TTT's side and the
contract are in its `.claude/features/soccer-cam-integration/device-sync.md`.

**Decided.**
- **One check-in** (`IDeviceLink.check_in` → `CheckInReply`) carries health and camera contact
  and returns commands, camera enablement and two change counters (`work_version`,
  `schedule_version`). It goes to the `check_in_url` handed out at sign-in; renewal goes to the
  `token_url`. Both are opaque addresses stored with the session: soccer-cam names no database
  or auth provider. The old heartbeat, camera-status, pending-commands and machine-cameras calls
  and the API refresh route are gone. A session saved before this has no addresses, so it signs
  out when its token expires and the operator signs in again.
- **Fetch only on a change.** `RemoteChanges` (one per app, `video_grouper_app.py`) records the
  counters; the work poller, clip discovery, highlight reels and the schedule each hold a
  `VersionWatch` and fetch at start-up, when their counter moves, and after a failure on a
  doubling wait (60 s to 10 min). The schedule also refreshes every 24 h
  (`SCHEDULE_MAX_AGE_SECONDS`), because TTT refreshes external calendar feeds only when asked;
  6 h was rejected as it alone would cap the free hosting tier at about 60 installs. Footage
  turning up locally moves no counter, so work this install could not serve is listed again
  when a local recording changes, including its game video appearing without a status change
  (at most once a minute). A fetch that worked only in part (one of two clip queues, one
  camera's stitch-profile lookup, one camera's registration, a clip record TTT refused) never
  marks its counter seen: it is retried on the same doubling wait. The counters are per-account
  sums, so each check-in reply carries the account its token named, and another account (or
  signing out) starts a new generation in `RemoteChanges`: consumers see `(generation,
  counter)`, so an equal sum under another account still reads as a change, for every
  consumer at once.
- **Sync addresses must be HTTPS** (plain HTTP only to a loopback host, for local
  development); a session handing out anything else does not check in. A request takes its
  token, address and key from one session snapshot. Error bodies from the sync addresses are
  quoted redacted (tokens, refresh token, key, anything JWT- or bearer-shaped) and cut to 300
  characters.
- **Adaptive cadence.** Every 60 s while active (local work, unsent command results, a command
  just arrived, a counter moved, from 30 min before a scheduled game to its end); idle starts at
  120 s and grows ×1.5 per quiet check-in to 300 s. Each check-in announces its planned wait
  (`p_next_check_in_seconds`) so TTT can tell when the install is late. A local change in the
  web UI asks for a check-in at once (no sooner than 15 s after the last). A throttled reply
  waits what it asks. Signed out, or no check-in address: no network calls at all.

## 2026-12-04 (pending): A GPU runtime for the Windows installer

**Status.** Not decided. The ball detector is being redone. Re-measure these options with the new
detector (DirectML first) before choosing. Mark's lean: probably DirectML.

**Context.** The installer ships onnxruntime-gpu's CUDA provider without the CUDA 12 / cuDNN 9
libraries it loads, and no other GPU provider. Ball detection therefore runs on the CPU on every
customer PC (STATUS 2026-12-04, EXP-DEV-2). Today's installer is 394 MB (NSIS default zlib).

| option | installer change | hn4 speed (EXP-DEV-2) | runs on | redistribution | failure modes |
|---|---|---|---|---|---|
| A. Bundle CUDA 12.9 runtime, cuBLAS, cuFFT, cuDNN 9.5.1 | +1.91 GB of DLLs (cublasLt 669 MB, cuDNN 849 MB, cuFFT 287 MB). +1.32 GB deflate (installer ~1.7 GB); 931 MB with LZMA | 1060: 0.29 s per tile | NVIDIA only | CUDA EULA Attachment A and the cuDNN supplement §2 allow the runtime DLLs inside an application. The copy must be private to the app; "only for use in systems with NVIDIA GPUs" | Near NSIS's 2 GB limit with zlib. cuDNN newer than 9.5.1 fails on Pascal. Needs a driver new enough for CUDA 12.9. Every user downloads it, NVIDIA or not |
| B. onnxruntime-directml 1.24.4 instead of onnxruntime-gpu | DirectML.dll (19 MB) replaces the 313 MB CUDA provider: smaller installer | 1060: 0.49 s per tile (1.7x CUDA). Iris Xe: 4.9 s per detected frame (CPU 26.2) | Any DirectX 12 GPU (NVIDIA, AMD, Intel) | Microsoft.AI.DirectML licence §1(a) allows distribution inside an application | Slower than CUDA on NVIDIA. The first inference compiles the graph (12 s on Iris Xe). iGPU memory. Cannot be installed alongside onnxruntime-gpu |
| C. OpenVINO (onnxruntime-openvino 1.24.1 + openvino) | +236 MB DLLs (+83 MB deflate) | Iris Xe 4.24 s/frame (EXP-DEV-1, experiment/clean-ball-labels) | Intel CPU/iGPU/NPU only | Apache-2.0; runtime third-party notices not yet read | Doesn't help NVIDIA or AMD. Another ORT build to choose between |
| D. Keep the installer; download NVIDIA's CUDA wheels on first run on an NVIDIA PC | none | as A | NVIDIA | Users fetch NVIDIA's own packages; we redistribute nothing | First run needs ~1.3 GB from the internet. More moving parts |

Whatever is chosen, the CPU fallback check (next entry) stays: it is how a broken GPU path is
seen.

## 2026-12-04: Ball detection checks where its nodes run, and tells the camera manager when it is on the CPU

**Context.** The fallback report from the entry below went only to a log line and to
`detections.json`, and nobody reads either while a game is processing. The Windows installer built
from main ships onnxruntime-gpu's CUDA provider (`onnxruntime_providers_cuda.dll`, 313 MB) but no
CUDA 12 runtime, cuBLAS, cuFFT or cuDNN DLLs, and no DirectML. On a PC without a separate CUDA 12 +
cuDNN 9 install, session creation drops CUDA (`cublasLt64_12.dll` missing) and every ball detection
runs on the CPU. A 90-minute game then takes days. `get_providers()` also cannot see a GPU provider
that stays registered while its nodes run on the CPU.

**Decision.**
- **Check node placement.** `ball_detect` opens its session with ONNX Runtime profiling on. After
  the first detected frame it ends profiling and reads the provider of every node from the trace.
  The trace is removed and later frames are not profiled. A run counts as a GPU fallback when a GPU
  provider was requested and either the provider was dropped, no node ran on it, or more than half
  of the kernel time was in CPU kernels. The final check after the run (a provider that failed
  mid-run) stays.
- **Report it at the first frame, not at the end.** The status goes to
  `<storage>/ball_detect_execution.json`. The dashboard shows a banner while the latest record is a
  fallback; a later run on the GPU replaces the record and clears the banner. The camera manager
  also gets one NTFY alert per cause per service run, through `StepContext.notify`.
- **Record it in `detections.json`.** `model.execution` gains `placement` (nodes and kernel time
  per provider, CPU share) and `seconds_per_detected_frame`.
- **Still not fatal.** A PC with no usable GPU can only run detection on the CPU. Failing the step
  would leave those users with no detection at all.

**Rejected.**
- A timed probe against a per-device speed table: speeds vary too much between GPUs to separate
  a slow GPU from a CPU, and the trace names the provider directly.
- `session.disable_cpu_ep_fallback`: it refuses sessions where shape nodes legitimately run on
  the CPU.

**Open.** The installer itself still cannot run on a GPU. Choosing a runtime is the pending
entry above.

## 2026-12-04: Team Tech Tools failures are reported, not swallowed

**Context.** The 2026-12-04 integration audit found the install's TTT work failing silently: a
clip request it couldn't deliver stayed open with no reason, a refresh token TTT had revoked was
retried every minute forever, and a clip whose upload produced no video was reported ready.

**Decision.**
- A clip request this install can't deliver keeps its status (it is retried on the next poll),
  and the install reports *why*, once per distinct reason, through TTT's delivery-error route. The
  reason is a short operational sentence: no footage paths or credentials.
- Sign-out on `invalid_grant` only. Network errors, 429 and 5xx are "try again later" and keep the
  session; the 60-second refresh backoff is unchanged.
- "Ready" means there is a video to watch: no YouTube id, no ready.
- The built-in default API host is the production API host, not the web app's.

**Rejected.** Releasing a game-session request back to the team on failure: a request the
install will deliver once the game is trimmed would bounce between states on every poll.

## 2026-12-04: onnxruntime-gpu stays below 1.25, and ball detection reports a GPU-to-CPU fallback

**Context.** On a GTX 1060 (Pascal, driver 566.14) two runtime combinations failed in the same way:
- onnxruntime-gpu 1.32 with its `[cuda,cudnn]` extras brings CUDA 13 libraries, which have no
  Pascal support.
- onnxruntime-gpu 1.24.4 with cuDNN 9.29 fails to initialise cuDNN at the first convolution.

In both cases onnxruntime keeps going on the CPU. Session creation drops a provider that cannot
load, and the Python `InferenceSession.run` resets the session to CPU after an execution-provider
failure and retries. Neither raises, so detection silently ran 6–9x slower per tile. onnxruntime-gpu
1.24.4 with CUDA 12.9 runtime libraries and cuDNN 9.5.1 ran on CUDA. Measurements: EXP-DEV-1 on
the clean-ball-labels experiment branch.

**Decision.**
- **Pin `onnxruntime-gpu>=1.24.4,<1.25`.** 1.24.4 is the verified version. 1.25–1.31 have not
  been tested on Pascal, so raising the ceiling needs a run on a GTX 10-series card first.
- **cuDNN is not pinned here.** It is not a dependency of the product. The Windows installer
  does not ship it (STATUS 2026-11-30), and the training extra gets it through torch.
- **Report the fallback.** `create_session` checks the session's providers after creation and
  logs a warning that names the GPU and the likely cause. `ball_detect` checks again after
  inference, because a run-time failure only switches the session to CPU during the run. It also
  records `model.execution` (`providers`, `requested_gpu`, `gpu_fallback`, `warning`) in
  `detections.json`. A fallback is reported, not fatal: detection on the CPU is slow but
  correct.

## 2026-12-03: Field outline v3 is trained from human-set polygons only, and replaces v2

**Context.** field_outline v2 was trained on labels from a reference model and is not released
openly. A model we can release openly must come from labels we made.

**Decided.**
- **Labels.** Field-outline training labels come only from human-set `game.json` polygons (sources
  `human`, `human_field_edit`), plus frames with no pitch in view that a person has checked. No
  model's output is used in training, validation or test labels. The loader refuses any other
  label source.
- **Initial weights.** Only torchvision's ImageNet weights; never an earlier field-outline model.
- **Split.** Placements are split by team and venue key, with chosen test placements.
- **Frame filtering.** Setup and teardown frames are dropped by a pose check against the game's
  typical frame.
- **No-field frames.** These are labelled with every score at 0. The best checkpoint is the one that
  accepts the fewest of them, then has the lowest pixel error.
- **v3 replaces v2** (EXP-FO-01): it is better on every held-out placement and refuses frames
  with no pitch.

**Why.** It gives a model whose provenance is entirely our own. On placements neither model
trained on it more than halves v2's mean pixel error (19.2 vs 54.2 px) and its p95 (40.8 vs
192.8 px). The first v3 run without no-field frames accepted every frame from rooms and walls;
the no-field frames fixed that and made the field outline more accurate too.


## 2026-12-03: How training-label provenance is described in this repository

**Decision:** Records describe where a training label came from, truthfully, in one of three ways:
"human-set" for a placement a person made; a hint that a person reviewed or corrected is described as
exactly that; and a machine-generated target from another model is "labels from a reference model".
Records keep measured results. Material removed from these records under this rule is kept privately.

**Why:** This is a public repository; the provenance terms stay truthful and consistent.

---

## 2026-12-06: Human inputs are correct and frozen for the rest of the release process (Mark)

**Decision.** Everything a person provided is taken as correct and fixed from now until the
release decision: ball labels, field polygons, game phases (kickoffs, halves) and game metadata.
Mark, verbatim: "Can we establish that all inputs from a human are assumed to be "good" and
static for the remainder of the process? I'm not going to keep iterating on labels".

**Why.** Guards against a person correcting an input after a run used it were adding review
rounds and code, while no such correction is planned.

**How to apply.** The gate needs no guard whose only job is catching a later human edit, so
none is added (the round-9 review's "polygon corrected after binding" check was dropped). Guards
still cover machine-made inputs and outputs: detections, dumps, models, video files and their
copies. This goes with the scope Mark set the same day: safeguards cover correctness bugs and
accidental held-out leaks, not deliberate tampering. If a human input does change, that is a new
decision: say so, and re-run what used it.

## 2026-12-05 (g): B's training data complies with the clean-provenance rule; 22 untraceable targets are excluded from all future training (Mark)

**The rule (DECISIONS 2026-12-05):** "no model is trained on another model's outputs; a fast
model is trained on human labels only (hints from a model are allowed only when a person confirms
them)."

**What the audit found (EXP-PROV-1, checked on the server data).**
- The 512 linked labels are person verdicts on hints from public pretrained open detectors only.
- B's 2,489 human-GT targets (2,073 train + 416 val) are person verdicts given on hints from the
  reference tool's detections and from `hm_reolink_hn2`, a model we trained. Of these:
  - **281** are exact accepts of a reference-tool hint;
  - **7** are exact accepts of a hint of unrecorded origin;
  - the rest were clicked or moved by the person.
- **22** targets have no surviving review set, so no record of the person's verdict exists beyond
  the label row itself.

**Mark's ruling:** "Compliant; drop 22 later". Every traceable target was confirmed by a person,
which meets the rule as written. B and its running gate stay.

**The 22 are excluded from ALL future training**, detector and selector alike. They stay in B
(already trained); "drop later" means the rows are removed from the games' `ball_labels.jsonl`
before the next build. The list is committed as `training/data_prep/excluded_targets.json`.
`assert_no_excluded_targets` hard-fails `build_reference_label_games` (the heatmap store, the
detector tiles, hard-negative mining) and `build_selector_labels` if any of them appears: same
game, `seg`/`f`, within 1 px. A builder never filters them silently. Until the rows are dropped,
those builders refuse the four games below.

| game | review set (no longer on the server) | segment, frame (`seg` / `f`) |
|---|---|---|
| `flash__2026.05.09_vs_Cleveland_Force_SC_White_home` (val) | `__diverge` | `RecM09_DST20260509_145111_145610_…2E666587` f4776; `…150111_150611_…2E6576FB` f4876; `…151611_152110_…2E3FA68C` f664; `…152111_152610_…2E3DF60B` f1268; `…153111_153611_…2E3C70C2` f4904; `…153611_154110_…2E417612` f2740; `…154111_154611_…2E8F93F2` f5592, f5594; `…154611_155110_…2E6555DA` f3348; `…160111_160610_…2E670AFC` f1492; `…160611_161110_…2E65A2B9` f2724, f5900 (12) |
| `heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28` | `__disagree` | `…192300_192759_…2F11D116` f892 (1) |
| `heat__2026.05.30_vs_Fairport_away` | `__diverge` | `…160139_160638_…2E503049` f2996; `…161139_161638_…2E4FCCC6` f1936; `…162139_162638_…2E5017DE` f2112; `…163639_164138_…2E78518E` f4600; `…165139_165639_…2E788FCD` f1304, f4528; `…170139_170639_…2E785E06` f4312 (7) |
| `heat__2026.06.04_vs_Irondequoit_away` | `__disagree` | `…192408_192907_…2EBAAEC1` f2324, f2326 (2) |

Full segment names and points: `excluded_targets.json`.

**Addendum (2026-12-05, later; Orchestrator, Mark informed): rows added on the same basis, and
the exclusion is explicit.**

*More rows, same basis.* Every other row from the four missing sets is added, because none has a
surviving review record. The list is now 42 rows:
- the 22 ball targets above;
- 2 `not_visible` rows (Cleveland Force `__diverge`, seg `…145111_145610_…2E666587` f4768 and
  f4770). Human-only selector training uses these as negatives;
- 18 ball rows that never became targets on their own. Each sits 1-2 frames after one of the 22,
  at the identical point, and shares its frame with a row from a surviving set (`__near`, `__hard`
  or `__diverge`), which the loader uses (the last row wins). Dropping them changes no target.

The request was for "20 non-ball rows". There are only 2: the 20 came from subtracting the 22
ball targets from the 42 rows.

Also on one excluded frame (Cleveland f5594) a surviving `__disagree` row holds the same point
with the same timestamp. After the exclusion that traceable row remains the target there. The
identical points suggest the missing sets partly duplicate surviving verdicts; this is recorded,
not acted on.

*Explicit exclusion, not a hard fail on presence.* The per-game `ball_labels.jsonl` stores are
canonical and append-only and are never edited, so "drop later" is done in code:
- `TargetExclusions` (`reference_label_dataset.py`) drops the listed rows inside
  `load_human_labels`. Match: game, set, `seg`, `f`, action and `src`, plus the point within 1 px
  for a ball.
- Each dropped row is logged (`EXCLUDED TARGET …`).
- The list's sha256 and per-game counts go into the build's output:
  - the heatmap store's `index.json` summary;
  - the detector tiles' `build_manifest.json`;
  - the selector labels' `params`;
  - the mined store's index.
- It hard-fails if:
  - the list is missing or unparseable;
  - a listed row is not found in a game the build loads (the data drifted);
  - an entry matches more than one row.
- Every builder of detector or selector targets applies it: `build_reference_label_games` (heatmap
  store, detector tiles, hard-negative mining) and `build_selector_labels`.

**Correction (2026-12-05, later still; gate steward found it, Orchestrator ruled): one click
saved twice is one target, and the set name is no longer part of the match.**
- A listed click is often also saved under a surviving set name, with the same timestamp and the
  same point. On the 4 games' `ball_labels.jsonl` copies (22:15) that happens for 19 listed rows:
  Cleveland Force 11 (10 `__near`, 1 `__disagree`), Fairport 05.30 7, Pittsford 05.07 1.
- Matching on the set name dropped only the listed copy. **The twin passed through, so 19 excluded
  points were still training targets under the rule above.** The claims "dropping them changes no
  target" and "that traceable row remains the target" (f5594) were reasoned from set names; both
  meant a listed point stayed in the targets. They are withdrawn.
- Ruling (Orchestrator): copies of one target (same game, `seg`, `f`, action, `src`, point within
  `match_px`) are that one target, so every copy is dropped. Each extra copy is logged
  `EXCLUDED TARGET DUPLICATE` and counted. Copies that differ from each other by more than
  `match_px` hard-fail, and so does a row that matches two entries.
- The match is now game (by its segments), `seg`, `f`, action and `src`, plus the point for a
  ball. The record adds `rows_dropped_per_game` and `duplicate_rows_per_game`.
- On the copies, after the change: 42 targets applied, 61 rows dropped, 19 duplicates, and 0
  listed points left among the targets. Human balls: Cleveland 394, Fairport 05.30 130, Pittsford
  506, Irondequoit 7.
- The same review also extended where the list applies:
  - `load_human_labels` applies the committed list to every caller, evaluation truth included.
    `eval_detector --json-out` records it.
  - `train_v4_heatmap` refuses a far-label set on the list.
  - Consumers refuse an output with no record of the current list, or a record of an older one:
    the heatmap trainer (store and mined store), `kill_test_selector` (selector labels) and all
    three `detr_arms` trainers (tiles).
- A `/code-review` pass on that change found four more routes, now closed:
  - **Final labels.** Without its listed row, a frame could still take a linked pick or a
    reference-track pick. A frame that a listed `not_visible` used to suppress could too.
    `build_reference_label_games` and `build_selector_labels` now drop every final label on a
    listed frame, whatever its source (`final_labels_dropped_per_game`).
  - **Far-label sets.** `train_v4_heatmap` and `build_human_crops` read `labels.json` directly.
    A ball click in a listed game's surviving set, within `match_px` of a listed point, is now
    dropped; a listed set hard-fails (`set_clicks_dropped_per_game`). Set frames are not
    matched, because their indices do not reliably map to `seg`/`f`.
    - On the copied sets this drops 21 clicks: Cleveland 13, Fairport 05.30 7, Pittsford 1.
    - 20 of them have a listed click's timestamp.
    - One (Cleveland `__disagree` frame_idx 30308, 07-09) is a later click at a listed point
      (f664/666, 07-06). It is traceable but dropped anyway: over-exclusion is the safe side
      (Orchestrator delegated; flagged).
  - **Pinned stores.** The heatmap trainer checks the index it actually trains on, a pinned
    `index_vN.json` included. Each mining round and human-crop append now adds its own record,
    and every one must name the current list. Mined or human-crop items without a record are
    refused, and so is a bare-list index.
  - **Unapplied records.** A record must say `applied: true`: a list that was loaded, with no
    data run through it, is refused.
- The Review gate (same day) found that a far-label set's game came from its name prefix: a
  set from a listed game without the prefix passed through unfiltered. Fixed:
  - A set's game is now the `game_id` of the `game.json` beside its manifest's `clip`, and its
    name is the manifest's `set`. Either one unresolved hard-fails the build.
  - Census of all 133 sets on D:\training_data\far_label (copied read-only):
    - 117 resolve to a game;
    - `heat_0604_near_close` (Irondequoit 06.04, a listed game, no prefix) had been read
      unchecked. It holds no copies.
    - Both trainers read 82 sets each and drop 21 clicks. Per set: Cleveland `__near` 10,
      `__disagree` 2, `__seg12` 1; Fairport 05.30 `__hard` 7; Pittsford 05.07 `__diverge` 1.
  - Two sets the trainers read cannot be resolved, so they now stop the build:
    - `guzzetta__2026.05.07_vs_Pittsford_Mustangs__queue`, whose clip is a raw recording
      directory with no game.json;
    - `irondequoit`, a test clip (train_v4_heatmap only).
    Neither holds a listed point today. Leave them out with `train_v4_heatmap --include-sets`
    or `build_human_crops --exclude`.
  - `load_human_labels` now decodes strictly and hard-fails on a malformed row instead of
    skipping it. The copied games have 0 such rows.
  - Evaluation truth follows the targets' rule: `eval_detector` and `tile_policy_sim` both drop
    truth on listed frames. Scoring a frame whose verdict is untraceable is the same risk as
    training on it.
- `_meta.match` in the list now states this rule. That changed the list's sha256 (now
  `1e571e05…`), so every store, tile set and selector-label file built before it is refused
  until rebuilt.

**Addendum (2026-12-05, overnight; Review gate and Orchestrator, Mark asleep, decided by the
Orchestrator): every target and every truth point traces to a person's verdict.** The
Review gate's second pass found more routes, and the Orchestrator found two more:
- **Linked labels need a recorded verdict (Orchestrator decision).**
  - `clean_label_proposals link` writes `src: "human"` plus `verdict: {set, ts}` only for a
    label the person accepted or clicked in a review set. A ball verdict with no
    `submitted_at` stops the run.
  - Without `--verdicts`, link writes `src: "auto"` and no verdict.
  - A `--direct-labels` build (`build_reference_label_dataset`, `detr_arms`) now hard-fails on
    any row without a recorded verdict. A linked file passed as reference detections
    hard-fails too.
  - On the copied sets, all 34 review-link sets carry a time on every verdict.
  - Existing linked files have no `verdict` field. They are refused until `link --verdicts` is
    re-run.
- **Carried verdicts (Orchestrator decision).** `review-set --carry-from` used to copy a
  verdict by frame number alone. It now carries one only when the game, the hint source, the
  `seg`/`f` and the hint point (within `match_px`) all match. Otherwise the frame goes back to
  unreviewed.
- **Selector labels.** The reference track is interpolated across a dropped frame, and a
  person's label up to 4 frames away snaps onto the grid. Either could put a label on a
  listed frame. `build_selector_labels` now drops the label on any listed frame after snapping.
- **Partial heatmap stores.** `index.partial.json` records the list's sha256 and a digest of
  each finished game's labels. A resume against another list, or with changed labels, is
  refused. A record must now carry `per_game`.
- **Cached and read-direct truth.**
  - `eval_detector --dump-cands` pickles record the list. `kill_test_selector --eval`,
    `sweep_tracker`, `compose_verdict` and `static_persistence` check that record.
  - A pickle from before records is refused (first written as a re-filter; changed below).
  - `tile_runtime_bench` reads truth through `load_human_labels` and records the list in its
    `meta.json`; scoring refuses frames with no record.
  - `world_model/clip_eval` reads a set's clicks through `set_identity` and `filter_set_clicks`.
- **Copied verdicts with no point.** Each list entry now carries its row's `ts`. A click in a
  surviving set with the same verdict time is dropped whatever its action. This catches the
  listed `not_visible` (Cleveland f4770) copied into `__seg12` frame_idx 4768. Both trainers now
  drop 22 set clicks.
  - Schema `excluded_targets/3`. The new sha256 refuses everything built before it.
- **Correction: 2 listed verdicts were still in `ball_labels.jsonl` under another frame** (my
  own `/code-review` pass led to it).
  - Cleveland `__seg12` holds the two listed `__diverge` verdicts (ts 07-02T19:06:02.24 and
    :06.19, identical to the microsecond) under segment `…2E685C2A`: a `not_visible` at f4768
    and a ball at f4776 [5292.6, 438.3].
  - The seg/f match missed both, and so did my earlier "0 leaked" check, which used the same
    match. The ball was a training target and the `not_visible` a negative.
  - **B's training data included both.** Mark's ruling is unchanged (Orchestrator): B was
    trained before the ruling and keeps its listed targets ("drop later"). These 2 copies are the
    same targets, so they are covered by it; future builds drop them.
  - The two copies sit one segment-hour apart (`__diverge` on `…2E666587` f4770/f4778, `__seg12`
    on `…2E685C2A` f4768/f4776), so one of the two frame mappings is wrong. That is documented,
    not resolved (Orchestrator).
  - The loader now also drops any row of the game whose `ts` equals a listed ISO verdict time,
    logged `EXCLUDED TARGET TIME COPY` (`time_copies_per_game`: Cleveland 2). Its frame joins
    the listed frames for final-label drops.
  - The 21 entries with the integer `ts` 1783890969 (2026-07-12 21:16:09, one bulk write, not a
    verdict time) are never matched by time. They match by seg/f and point only, as `_meta.ts`
    states.
- **Same pass, also closed:**
  - `link --verdicts` passes each review set's verdicts through `set_identity` and
    `filter_set_clicks`. A copied listed verdict is withdrawn, not a label; 0 on the 34 copied
    review-link sets.
  - `load_confirmed_labels` refuses a verdict whose time is a listed one.
  - `review-set --carry-from` filters what it carries the same way.
  - `link --verdicts` drops linked labels on listed frames before its every-label-reviewed
    check. Sets made before the list skipped those frames as human, and the check would
    otherwise stop the re-run.
  - `build_selector_labels` drops a label within the snapper's `GOLD_TOL` (4 frames) of a listed
    frame, not only on it: grid and listed frames rarely coincide.
  - A candidate dump with no exclusion record is refused, not re-filtered. A guard never warns
    and continues.
  - **Partly overruled (Orchestrator, same night): evaluation may opt in to legacy dumps.**
    - Training builders keep refusing them (`build_selector_labels --dump`).
    - The `eval_detector --dump-cands` readers take `--legacy-refilter`: `kill_test_selector
      --eval`, `sweep_tracker`, `compose_verdict` and `static_persistence`.
    - With the flag, a dump with no record has its truth re-filtered against every listed ball
      point (within `match_px`; copies of a listed verdict carry its point). A `LEGACY` JSON
      line records the list's sha256, the truth counts and the drops per listed game.
    - A stabilized legacy dump is refused even with the flag: its truth was shifted off the
      listed raw pixels. A dump with a stale record is refused whatever the flag.
    - Without the flag, nothing changes: the dump is refused.
    - The full-game candidate dumps (`dump_game_candidates`: the gate's 008d/008e tile dumps,
      read by `tile_policy_sim` and `roi_tracking_sim`) hold no truth. Their truth comes from
      `load_human_labels`, which filters it, so this check never applied to them.
    - `clip_eval` and `tile_runtime_bench` read no dumps.
  - Review-set manifests record the clip as an absolute path.
- On the copies after this: 61 rows and 2 time copies dropped from the four games, 0 rows left
  with a listed verdict time, and 22 far-label set clicks dropped.
- **Hardening.**
  - The list's `match_px` and points must be finite, and `match_px` must be positive.
  - A segment named twice in game.json hard-fails.
  - One `TargetExclusions` loads one game at a time.
  - The shared default list reloads when the file's bytes change.
- **Truth outside this list.** `render_gate` and `tile_policy_sim --truth-labels` score
  against a separate truth set (`render_gate truth-set`). A person labels it fresh: uniform
  in-play frames, no hint, in its own `__render_gate_truth` set.
  - It never reads `ball_labels.jsonl`, and no truth set is on the list.
  - The three truth sets copied tonight held no clicks yet.
  - EXP-BALL-81's Limitations record this.

**Overnight decisions (2026-12-05/06; Orchestrator, Mark asleep).** These came after the far-label
sets were found to hold the reference tool's rows (EXP-PROV-2: none reached a checkpoint).
- **Only a person's verdicts are set clicks.**
  - `filter_set_clicks` (every far-label set reader: `train_v4_heatmap`, `clip_eval`,
    `link --verdicts`, `review-set --carry-from`) drops any row whose `source` is not `human`.
    Each drop is logged and counted per game (`non_human_set_rows_dropped_per_game`). Two
    verdicts on one frame hard-fail.
  - `link --verdicts` refuses a review set holding any row that is not a person's.
  - On the 93 copied sets with a game: 549 non-human rows dropped (Cleveland 104, Pittsford
    05.07 179, Chili 170, Spencerport 82 (held out), Fairport 06.06 2, Lakefront 06.07 12).
    0 duplicate frames, 0 sets refused.
- **A not_visible copy needs its time.**
  - In a set of a game on the list, every person's click must carry `submitted_at`. Without it,
    a copy of a listed verdict that has no point could not be recognised, so the set is refused.
  - Census of the copied sets: 0 such clicks, so nothing is refused today.
- **Safe defaults (policy 1).**
  - `build_reference_label_games`, `build_reference_label_dataset`, `detr_arms tiles` and
    `build_selector_labels` build from a person's labels alone by default: linked labels that
    each carry a person's verdict, plus `src: human` rows. A clean build with another `human_src`
    is refused.
  - The reference tool's track supervises only behind `--allow-reference-track`, which writes
    `provenance: "NON_CLEAN"` into the output (store summary, tile manifest, selector-label
    params). `mine_hard_negatives` places negatives by that track, so it needs the flag and
    marks the store it appends to NON_CLEAN.
  - `train_v4_heatmap`, `kill_test_selector` and `detr_arms` training refuse anything but
    `CLEAN`. A missing record is refused too: it was built before provenance was recorded.
  - `--direct-labels` and `--human-only` are now the default. They are still accepted, so
    existing scripts run.
- **LEGACY is diagnostic only (policy 2).** `kill_test_selector` refuses `--save-net` with
  `--legacy-refilter`, and `compose_verdict` prints the table but composes no verdict. The
  print-only tools (`sweep_tracker`, `static_persistence`) keep the flag. Their output carries
  the `LEGACY` line.
- **Recipes never write `src: human`.** The two overnight selector recipes
  (`docs/selector_recipes/overnight_selector*.py`) appended far-label clicks to the canonical
  `ball_labels.jsonl` as `src: "human"` with a fresh integer `ts`. They had no exclusion list,
  no source check, and took the game from the directory name. They now stop before STEP 0.
  The canonical store is never edited by a recipe.
- **Review gate's other items.**
  - Each mining or human-crop round's record states `items_added`, and the rounds must sum to
    the store's items of that kind.
  - `render_gate score` and `tile_policy_sim --truth-labels` check that the truth manifest is
    this game's `__render_gate_truth` set with `hint_source: "none"`.
  - `build_viewport_benchmark` writes `viewport_benchmark.meta.json`: game, sha256 and the
    exclusion record. `replay_fullgame`, `plan_camera_path` and `build_far_label_queue` refuse a
    benchmark without a matching current record.
  - `kill_test_selector` checks every eval dump before it trains or saves a net.
- **The canonical labels' reference rows (EXP-PROV-3).** `ball_labels.jsonl` holds 549
  `src: "autocam"` rows (the labeller saved the reference tool's hints). Callers that left
  `src` out read them as a person's labels. `load_human_labels` now drops every row that is not
  `src: human` for every caller, by recorded provenance, without a list entry and without
  editing F:. The recipes' integer-ts rows (816) are all a person's verdicts.
  - Spencerport 05.31's 3 rows from the deleted `__disagree` set are not listed: each is a copy
    of a verdict that survives in `spc_lastwindows_spans` or `spc_true_agree_spans` with
    `source: human`. A listed time would drop those too.
  - Past viewport-benchmark human-tier numbers are flagged for recompute (EXP-PROV-3).
- **Review gate round 3 (2026-12-06).** Each reader now proves where its labels came from:
  - `clean_label_proposals link` writes a `linked_labels/2` producer record as line 0;
    `load_confirmed_labels` refuses a file without it (made before the linker checked each
    verdict's `source`), with an unchecked one, or one for another game. **Re-link.**
  - The viewport benchmark's record carries a digest of the person labels it was built from;
    `read_benchmark` recomputes it and refuses a stale benchmark. **Rebuild with `--force`.**
  - Release-gate truth (`render_gate score`, `tile_policy_sim --truth-labels`) has one reader,
    `load_truth_set`: `source: human` rows only, once per frame, only on the manifest's
    sampled frames, exclusion list applied; scores carry the truth sha256s and the list record.
  - Set clicks compare frames as integers; a listed game's verdict time must parse as ISO.
  - `train_v4_heatmap` trains on the index version it checked and refuses if the sha changed;
    `detr_arms` re-verifies the tile set after training and fails the run if it changed.
  - Round records' `items_added` must be non-negative integers.
  - `replay_fullgame --benchmark` refuses a missing file; `plan_camera_path` checks the
    benchmark before writing anything.
  - A human-only selector build snaps a label onto its own frame only (`gold_tol` 0, recorded in
    `params.gold_tol`). It refuses when fewer than half of the game's person labels sit on the
    dump's frame grid: with no reference track, a grid that misses them would ship a
    near-empty CLEAN set.
  - A `detr_arms` run whose tiles changed during training writes `REJECTED.txt` beside the
    checkpoint and exits non-zero.
  - **When to rebuild (Orchestrator, 2026-12-06):** both rebuilds are approved but done lazily.
    The owner of the step that consumes the file re-links it, or rebuilds the benchmark, the
    next time that step needs it, inside that step's deploy plan, with the rebuild's record
    shown. No standalone rebuild runs on the server while the release gate is running.
- **Review gate round 5 (2026-12-06).** Old artifacts are refused, never reused:
  - CLEAN is now `CLEAN:prov5`. Every verifier (`require_clean`) refuses an artifact recorded
    as plain `CLEAN`: tile sets, heatmap stores, selector labels. Tile sets must also carry a
    link record per linked game; selector labels need `gold_tol` 0. Rebuilt lazily (above).
  - Release truth: a missing `labels.json`, or one with no scorable row, refuses;
    `--min-labels` counts scorable rows. `render_gate pool` takes only scores carrying a truth
    record under the current list, one per model and game, all on the same truth bytes.
  - `detr_arms train-*` trains on a private copy of the tiles, verified against the manifest,
    and writes into staging. `--out` appears only after a final check; a failed run is renamed
    `<out>.REJECTED`. `resolve_index` returns the pinned snapshot it names.
  - Verdict times must be an aware UTC date and time; frames must be integers. On the server's
    109 review sets all 8,011 frames are integers and every person's time is aware UTC.
  - Nothing on a listed frame is a label: `load_human_labels` drops any other row on that
    frame too (an older verdict the listed one replaced).
  - Every tool reads a game's labels through `load_human_labels` (a person's rows, the list
    applied), most through `load_game_person_labels`, which also refuses a listed game with no
    file; a tool that loads the file directly fails on a missing one. Score outputs carry the
    exclusion record. Tools that show the reference tool's positions
    need `--diagnostic`.
  - The viewport benchmark's AutoCam tier skips listed frames; the benchmark is written
    atomically and its label digest uses exact values.
  - Each crop round records a hash of the store's items of its kind; a swapped item is
    refused. A human-only selector build with no ball target refuses.
- **Review gate round 6 (2026-12-06).**
  - **Only a verdict that says "no ball here" makes a negative (Orchestrator).** In
    `build_human_crops` that is `not_visible`. A crop is centred on a person's point or a
    random in-field point, never on a hint. `none` (ball unjudged), `obscured` (a hidden ball,
    present) and `out_of_play` (a stopped ball can lie on the field) make nothing, and are
    counted in the round's record. Arms A and B used no such negative (EXP-PROV-4).
  - **Excluded frames never score.**
    - The viewport benchmark records its lineage. Its reader refuses an older cache, and any
      row on a listed frame.
    - Release truth drops a person's row on a listed frame and records the count.
    - Every set reader refuses a point that is not a finite number.
  - **The pool.**
    - It compares each game's whole truth record (manifest, labels, scorable rows, list) and
      needs the current lineage.
    - It prints PASS/FAIL only for B_selB or A_selA pooled over the three gate games. Anything
      else is "information only".
  - **Unpublished runs are never read.**
    - A checkpoint is refused inside a `.staging-*`, `.tiles-*` or `.REJECTED*` directory, or
      under one with REJECTED.txt.
    - It is also refused when its `published.json` names another directory.
    - A failed publication is rejected like any other failure.
    - Runs from before publication records (B) load on their path.
    - `published.json` is matched by the run's directory name, so a run read through another
      drive mapping, or moved whole, still loads.
  - **A crop set adds all of its crops or none.** A set that fails part-way is removed and
    named in the round's `sets_skipped`, never only logged.
  - **Should-fixes.**
    - Crop appends check the store first.
    - Selector coverage needs every in-play not-visible frame on the grid.
    - The scorers refuse a benchmark with nothing to score.
    - Replay's `--out` writes `{rows, excluded_targets}`.
    - The tile copy hard-links `test/`, and the verifier checks its images.
- **Review gate round 7 (2026-12-06).**
  - **Lineage `CLEAN:prov6`.** Everything recorded under `prov5` or plain `CLEAN` is refused
    until it is rebuilt (lazily, by the consuming step's owner). Each human-crops round must
    carry `prov6`, so a round from an older builder (which could centre a negative on a hint)
    is refused even in a new store. A read-only scan of the server's JSON files on
    2026-12-06 found no artifact recorded under `prov5`.
  - **A not_visible negative needs not_visible on all three frames of its crop (Orchestrator).**
    A crop stacks frames f-2, f-1 and f, and a ball visible in an earlier frame would sit inside
    a "no ball" input. The rule is the simplest one and needs no geometry choice.
    - **Known limitation: it leaves no human negatives today.** A read-only count of the
      far-label sets on 2026-12-06 found 109 sets, 7,285 person rows and 995 not_visible
      verdicts in 79 sets. None has not_visible on both earlier frames: the sets sample sparse
      frames, with only 15 adjacent frame pairs in all rows. `build_human_crops` adds positives
      only, as arms A and B already trained (EXP-PROV-4), so nothing regresses.
    - **Options for Mark (not implemented):** (a) the labeller asks for f-1 and f-2 as well, so
      a not_visible frame can carry its two earlier frames; (b) negatives use a single-frame
      crop.
  - **Crop sets: strict and never rewritten.**
    - Frames are decoded strictly, and a set is refused unless every planned crop was made.
    - Crops are written under temporary names and renamed when the whole set exists.
    - A frame already in the store is never written again; one stored under the other verdict
      (its label changed) is refused.
    - The three gate games are held out by their canonical game IDs.
  - **Checkpoints load only by digest.**
    - `published.json` records the sha256 of every file in the run (weights and the configs a
      `save_pretrained` loader reads). A trainer that writes no weights file is rejected.
    - The reader walks the whole path for rejection marks, then needs the weights' digest in
      the nearest `published.json`.
    - Without one, only the digests in `PRE_PUBLICATION_WEIGHTS` load: B and the two pretrained
      RF-DETR bases (EXP-PROV-1's hash table).
    - `train-rfdetr --init-weights`, `tile_runtime_bench export` and `device_bench` (RF-DETR
      and D-FINE) go through the same guard. A library reads weights from their path, so the
      digest is checked again after it loaded; the one-class tile detector reads its bytes once.
  - **Truth frames follow game.json.** Every sampled frame's `seg`/`f` must agree with the
    game's own segment offsets, and listed frames are found through those offsets.
  - **Should-fixes.** `test/` is copied from `valid/` (no longer hard-linked) and verified
    whenever it exists; bench accuracy results carry their exclusion record.
- **Review gate round 8 (2026-12-06): append removed.**
  - **No store is appended to.** Every crop-store build writes a new directory: it is staged
    under a private name, checked (exclusion records, `CLEAN` provenance), given a completion
    record (`store_complete.json`: lineage, builder, the sha256 of its `index.json`, the
    exclusion list) and renamed into place. A published store is never changed, and the
    trainer reads only a store whose completion record names its `index.json`. This closes
    stale negatives after a verdict is corrected, rounds that added only gate games, and two
    writers clobbering one store.
  - Human crops are added once, while a store is built, from the whole of the current
    verdicts (`train_v4_heatmap --human-crops-from`). The `build_human_crops` CLI refuses and
    points there. Mining (`mine_hard_negatives --from-store A --out B`) builds a new store
    from a published one; the published one is linked, never changed. `--rebuild` in place
    is gone: build into a new directory.
  - In a human-crops set, a positive whose point falls outside its crop fails the whole set.
    A set that fails (decode, extract, unreadable clip, a point outside its crop) is named
    in `sets_failed`; a build that asked for human crops refuses to publish when any set
    failed or none were added. A set skipped by rule (gate game, no clip, no
    `manifest.json`/`labels.json`) is named in `sets_skipped`. The human-crop options
    (`--human-crops-exclude`, `-far-margin`, `-stabilize`, `-no-hwaccel`) are trainer flags.
  - An existing `--out` is used only if its completion record's `build_args` are the ones
    this run asks for; otherwise the run stops and asks for a new store. A mined crop is
    named for its new store, so it never writes through a link into the store it came from.
  - A store is bound to its crop bytes and its verdicts (Review gate). `publish_store`
    records every crop's sha256 (`crops_sha256.json`, itself hashed in the completion
    record). Before training, the trainer re-hashes every crop its index names, so a crop
    changed in place, here or through a store that links it, is refused. `build_args`
    includes a digest of every far-label `labels.json`/`manifest.json` it was built from and
    the exclusion list's sha256, so a store built before a verdict was corrected is not
    reused; the record's lineage must be `CLEAN`. Crops are not made read-only: on Windows
    that attribute is shared by hard links, so removing a failed staging copy would have to
    unset it on the published store's files too.
  - **Published runs.** `published.json` records the exclusion list its tiles were built
    under; every loader re-checks it against the current list. An empty weights file neither
    publishes nor loads. D-FINE (`train-dfine --base-model`, the labeler, the device bench)
    loads only a pretrained hub base or a private copy of a published run's checked bytes,
    the same guard as RF-DETR. RF-DETR refuses a bare file name, which it would resolve under
    its own cache.
  - Not covered by a test here: the transformers D-FINE loader, because transformers is not
    in the dev environment. The real RF-DETR 1.12.1 path runs in the steward's e2e.
- **Review gate round 9 (2026-12-06): held-out games by canonical ID only.** The base
  heatmap build held out the eval games by name tokens (`spc`, `0615`...), so a Niagara or
  Chili set under any other name was trained on. One list now: `reference_label_dataset.
  GATE_GAMES` (the gate's three; `detr_arms` imports it) and `HELD_OUT_GAMES` (those plus
  Irondequoit 06.15, the other eval-only game: EXPERIMENTS.md EXP-BALL-73, "Held out, never
  trained on: Spencerport 05.31, Irondequoit 06.15"; and EXP-BALL-49's correction note). Every builder skips them by the `game_id` in
  the game.json beside the data (far-label sets via `set_identity`, `find_configs` games,
  selector training pairs via their game dir), whatever `--holdout` or a name says; an
  unresolvable game is refused. Name-token and regex holdouts are gone.
  - **The trainer trains from what it checked.** `load_verified_store` reads `index.json`
    and the crop digests once, checks both against the completion record and every crop the
    index names; the datasets train from those parsed bytes and check each crop read against
    its digest (a write through a hard link mid-run is refused at that read). `--index-version`
    beyond v1 is refused; mining checks its base's crop bytes before linking them. A store
    read under another name than its record's (a staging directory a killed publish left) is
    refused.
  - **A store records what it was built from.** `inputs`: every file a build reads by
    identity (sha256; videos by size and mtime): each set's labels and manifest, symlinked or
    junctioned set directories as the build reaches them, the game.json beside each clip, the
    clips, polygons and the exclusion list; the reference-label builder records its games'
    game.json, detections, labels and video. Hashed before and after the build (a change
    during it refuses publication) and again whenever the store is used. `build_args` hold
    resolved paths. The reference builder writes `build_args` too.
  - **No model targets.** `--person-sidecar` (a detector's person boxes as loss targets, no
    person confirming them) is refused. `--resume` reads the checkpoint once and warm-starts
    only from this trainer's CLEAN checkpoint under the current exclusion list; `best.pt`
    records its lineage, exclusion record and warm start.
  - **Default initializers pinned.** The D-FINE hub base loads at a fixed commit with its
    weights' sha256 checked, from a private copy; a local directory with its name is refused.
    RF-DETR built without weights loads its cache default (rfdetr's `get_model_cache_dir`)
    through `checked_weights`: only the Base and Small digests in `PRE_PUBLICATION_WEIGHTS`.
  - **Should-fixes.** Publication loads every weights file (no tensors: rejected). A set with
    no human verdicts is named in `sets_skipped`; a set with verdicts whose clip is missing
    fails the build. Human crops (3-channel, no depth) cannot join a geo or depth store, and a
    store with crops of more than one shape is refused before publication.
  - **Own review of round 9.** A far-label set whose game cannot be resolved (no game.json
    beside its clip) is left out whole and named in the store record (`sets_left_out`; the
    human-crop builder: `sets_skipped`), not a build abort: its clicks can be checked against
    neither the exclusion list nor the held-out games, so they are never trained on. On the
    server (read 2026-12-06) 16 of 133 sets are such: every `spc_*` (Spencerport, held out),
    `heat_0615_*` (Irondequoit 06.15, held out), `irondequoit` (an Irondequoit test clip) and one legacy 05.07 queue
    set without a clip. A held-out set is skipped before its clip is looked for. Build inputs
    are hashed before any label is read, include the per-segment clips game.json lists, and
    are recorded only for the sets the build used. **Tightened (Orchestrator, 2026-12-06):**
    only the 16 sets pinned in `training/data_prep/identity_less_sets.json` (one more than
    first counted: `spc_tracker_uncertain1`) are left out; the file's sha256 is in the store
    record and the file is a build input. Any other set without a resolvable game fails the
    build, so a newly added set cannot silently vanish from training. The D-FINE pin covers its two config
    files. Recorded paths are resolved absolute paths: a store is used on the machine (and
    drive spelling) it was built on.
- **Review gate round 10 (2026-12-06): round 9 NO-GO fixed.**
  - **Box-detector splits** hold out every `HELD_OUT_GAMES` game (Irondequoit 06.15 too) in
    `--games`/`--val` and in the tile verifier; `--holdout` still names exactly the three gate
    games.
  - **Selector training binds each dump to its labels.** The dump is read once; its own
    recorded `game_id` must be the labels' `game_id` (which must be their game_dir's), not
    held out, and its sha256 must be the labels' `dump_sha256`; a directory dump is refused
    for training. `build_selector_labels` records `game_id` and `dump_sha256` (field names as
    the gate branch's) and refuses a dump of another game.
  - **Inputs bind the bytes used.** Keys are paths as discovered, each with its resolved
    target (a retargeted link is a change); a manifest or game.json is read once and the
    hashed bytes are the parsed bytes (reference discovery is re-derived from the hashed
    game.json bytes and must match); after the build, each used set's inputs must be
    exactly the before-set (a vanished or new member is a change).
  - **Recordings by full sha256, computed once (Orchestrator's decision).** Kept per game
    directory in the append-only `media_sha256.jsonl` beside the segments; each check reads
    size, mtime and a sampled hash (first, middle, last 4 MiB); any mismatch forces a full
    re-hash and a changed full hash is refused; the full sha is in the store's inputs.
    Stated limit: a change confined to unsampled bytes with size and mtime restored passes
    until the next full hash. Linked recordings are refused. A deliberate change (re-combined,
    re-trimmed) is accepted only by an operator's re-attestation with a reason
    (`store_versions.reattest_recording`, appended to the same file); stores built from the
    old bytes stay refused. A half-written row (killed append) is skipped (a full re-hash).
  - **Default initializers.** A box arm's cached library default is accepted only as its
    pinned bytes (not by the publication rule); a hub base's private copy holds only the
    pinned files.
  - **Resume** only from a checkpoint trained on the store this run trains on
    (`store_record_sha256`, the verified store's record digest). Field copies cannot be
    excluded cryptographically; binding them to a store that re-verifies is the check.
  - **Publication** loads every checkpoint into its arm's model with the consumers' strict
    loaders (exact tensors; no partial load and equal tensors; no missing, unexpected or
    mismatched key), per arm of `detr_arms`.
  - **Mining** refuses an inherited crop whose bytes changed after its base was checked, and
    inherits only the crops its base's record names.
  - Own review: the hub-format arm's publication loads the run's `best/` save directory; an
    arm built at a `--resolution` is checked at it; a dump is unpickled only after its digest
    matches; an inputs record from before round 10 is refused as such, not as "changed".
- **Review gate round 11 (2026-12-06): round 10 NO-GO fixed (Orchestrator's order).**
  - **A game decodes only its own recordings.** The video and every segment must resolve
    (links and junctions followed) directly inside the game's own folder, wherever they are
    opened (reference discovery, the crop builder, the segment decoder, box tiling, human
    crops); otherwise refused. A trainable game.json pointing into a gate game's folder
    trained that game's frames under the trainable id.
  - **The held-out list is part of every artifact's lineage.** Stores, published box runs and
    heatmap checkpoints record `held_out_games_sha256` (sorted `HELD_OUT_GAMES`); loading a
    store, seeding from a published run (`--init-weights`, labelers) and `--resume` require
    the current one. Runs published before Irondequoit 06.15 was held out are refused as
    seeds.
  - **A build parses only the bytes it hashed.** game.json, set manifests and labels.json,
    reference detections and person labels are read once into a `ReadOnce` at the pre-build
    hash, which is then sealed: the build parses those bytes (the crop decoder takes its
    segments and rotation from the parsed game.json and never reopens it), and a file not
    hashed first refuses. A relative clip is resolved from the working directory, as the
    decoder opens it. A set's identity is checked before any other skip (name regex,
    missing labels), so an unpinned unresolvable set always fails.
  - **The recording digest sidecar** is scanned, hashed and appended under an exclusive
    `media_sha256.jsonl.lock` (waits up to 30 min, then refuses naming the lock; never
    broken automatically). Rows are schema-checked; a digest that changes without a
    re-attestation, or a digest paired with another size or sample than it was first
    recorded with, is refused (no "latest wins").
  - **Selector labels** record the digest of the human truth (`ball_labels.jsonl`) they were
    parsed from (read once); training refuses them once it changes (a corrected verdict).
    The saved selector carries, per training pair, its labels, dump, game, truth digest and
    exclusion record. Full-game dumps record their `game_id` and each part's digest; label
    generation, replay and the far-label queue bind a dump to the game they work on (older
    dumps are refused there: re-dump). The gate's selector path uses pickle dumps, which
    were already bound.
  - **Unguarded trainers are refusal stubs (Orchestrator's scope decision).**
    `train_temporal`, `train_v4`, `create_temporal_dataset`, `train` and `train_v3` exit
    non-zero (run or imported), naming `train_v4_heatmap` and `detr_arms`; their code is in
    git history. The temporal net's model class moved to `training/models/temporal_ball_net.py`
    for inference on old weights. The pipeline's `train` task (tasks/train.py) refuses at
    entry: it trains on tile packs that no verified store covers, so it runs again only
    once it trains from a verified CLEAN store. It raises a RuntimeError so the worker
    records the reason as the task's failure (a SystemExit would end the worker).
    **Auto-enqueue today:** the orchestrator calls `_maybe_enqueue_training` every pass;
    the committed `config.toml` disables it (`min_new_games_for_retrain = 999`), and the
    code default (was 2) is now 999 too, so a missing config cannot enqueue it.
    `distributed/worker.py`'s `python -m training.train` now fails loudly (intended).
  - **Publication** also loads each `.pt` (as `.pth`) and the hub arm's image processor, and
    refuses any weights file no consumer loaded. Human crops give every set a disposition
    (name-excluded, no crop by rule) and record skipped verdicts per set.
  - Own review of round 11: the held-out decision in far-label assembly is made on the
    hashed game.json too; a full-game dump resumes only into its own run's `--out` (same
    game, checkpoint, parameters) and records only its spans' parts; the digest sidecar is
    read without the lock when nothing is appended (a read-only share verifies), and an
    access-denied lock (Windows, pending delete) is waited for; one game's out-of-folder
    video refuses only a run that uses that game; large label sources are dropped once
    parsed (`ReadOnce.take`); box tiling parses its label sources from the bytes hashed;
    a set folder with labels but no manifest is named; the saved selector's labels digest
    is of the bytes parsed.
  - **B's pinned pre-publication checkpoint (dd4b2c01) keeps its exemption from the
    held-out record.** Checked read-only on the server (2026-12-06): B's
    `cleanlab/tiles_link` train and valid COCO files name no `2026.06.15` game; the only
    Irondequoit images are 06.04 (trainable). The three gate games were already shown absent
    (EXP-PROV-1).
  - Still open, stated: the product loaders are stubbed in tests (their libraries are not
    in the dev environment); staging cleanup is best effort (the deployment is Windows,
    where the POSIX rename race does not apply); gate A's pinned exception is the
    steward's.
- **Review gate round 12 (2026-12-06): round 11 NO-GO fixed (Orchestrator's scope ruling).**
  - **Every other trainer or label producer refuses.** Only `train_v4_heatmap`, `detr_arms`
    and `kill_test_selector` train. The flywheel (it merged auto-filled labels into training),
    the distributed relay, shard, remote and go trainers, and the field-outline trainer and
    label generator (they train on reference-model outlines; the 2026-06-11 decision predates the
    rule) are refusal stubs or refuse in `main`. A test enumerates every entry point, so a new
    one fails CI unless it is guarded or listed.
  - **One recording resolver.** Every recording opened for training, evaluation or selector
    data is found and opened through `segment_decode` (`game_recording`, `game_probe_clip`,
    `open_recording`, `require_within_game_dir`); `eval_detector` and the miners included. A
    lint test fails any direct open elsewhere. A drive letter and the UNC share it maps to
    are one folder (file identity).
  - **One frame basis** (`segment_decode.FrameBasis`) for the exclusion filter, the heatmap
    base build and the human-crop build: the game's whole recordings (`combined.mp4`,
    `combined_rotated.mp4`, `*-raw.mp4`, any case) and its folder are game-wide, a game.json segment clip is local to that segment, any other clip has no place
    on the segments (refused for a listed game). A manifest's recorded `seg`/`f` must agree.
    The render_gate marker is that reader's alone. Found on the way, and verified on the
    server: from 2026-12-04 the heatmap base build cut segment-clip labels from the wrong
    segment. No store was built from far-label sets since, so no checkpoint is affected
    (EXPERIMENTS, EXP-PROV-4 correction).
  - **Publications certify only current ancestry.** Tile sets carry `tile_lineage: tiles:r12`
    and the held-out digest (older sets are rebuilt). `train-yolox` starts only from the
    pinned COCO weights. Candidate dumps carry their checkpoint's held-out record (a jsonl
    dump: through its proposals' producer record, its own bytes and published or exempt
    weights); `build_selector_labels` and `kill_test_selector` refuse any other. Selector
    labels record their game.json digest and train only against it; an npz export keeps its
    training pairs' provenance. A hub-format box arm's publication credits only the one
    weights file its loader reads.
  - **Resumes and hashes.** A candidate dump's resume identity holds the checkpoint's sha256
    and every output-changing argument; each part's digest is recorded as written and checked
    on resume and completion. A set polygon is parsed from the hashed bytes. A recording that
    changes while it is hashed is refused.
  - **A_selA is information-only; B_selB is the only release arm (Orchestrator, 2026-12-06,
    option (b)).** A's checkpoint (`cleanlab/arms/A_heatmap/best.pt`) has no held-out record,
    so its candidates can no longer build selector labels, and there is no exemption for it.
    The server's `selector_humanonly_A.npz` (c2c962f6…) has no publication record naming the
    current exclusion list, and the job that would write one (051a) needs A's candidate dumps,
    which this round refuses. So A_selA cannot earn a release PASS until A is retrained under
    the current held-out list. 051a is dropped from the order (it stays held). Gate item 052
    runs for information only, on the existing npz pinned by digest (`SEL_A_SHA256`
    c2c962f6d604e408178c9499932afaf8005f4951249d6ed903b4251244374590); any other bytes exit
    3. This amends 2026-12-05 (b) ("Only B_selB and A_selA can pass the gate"): until A is
    retrained, only B_selB can. The gate-code change is the steward's round-8 commit.
  - **Prior-frame negatives plan parked (Orchestrator, 2026-12-06).** Rev 5 got a Codex NO-GO
    (round 3). It is parked as it stands. Mark labels nothing for it. After round 12 ships,
    the only next step is a zero-label value check: existing eligible human windows against
    the detector's distractor positions, or a replay with false peaks removed.
  - Relative far-label clips are refused (no game.json can be found for them). On the server
    only two of 133 sets have one (`spc_divergence`, `spc_gt_reconfirm`), both Spencerport,
    which is held out.
- **Review gate round 13 (2026-12-06): round 12 NO-GO fixed (Orchestrator's orders).**
  - **Only a person's click is a heatmap positive.** `_ball_labels` keeps rows with
    `source == "human"` whoever calls it, so a model's positioned row never becomes a CLEAN
    target.
  - **Polygons are sealed.** The field polygons go through the build's one reader before the
    seal, so a fresh base build parses the hashed bytes (r12 refused every fresh build). A
    folder clip's whole recordings are recorded inputs. A test runs the real hash, seal and
    assemble path on a fixture.
  - **Proposals bind to their game.** A proposals jsonl whose producer record names another
    game is refused; the bytes certified are the bytes parsed (one read).
  - **Lineage `CLEAN:prov7`.** prov6 stores and label files (572d6bd7 to round 11, exposed to
    the wrong frame basis) are refused and rebuilt. A read-only server check found none: every
    artifact there predates lineage tagging. 008b, its selector training and 014 run on one
    side of the deploy; scores written before it are re-scored (render_gate refuses an older
    truth lineage).
  - **Exempt openers.** `io_benchmark` runs optimizer steps on game frames, so it refuses.
    The viewport queue and `phase_detect` open recordings through the resolver
    (`open_recording(..., within=True)` for a trimmed upload in a subfolder). `warped_pack`'s
    open is reachable only from the refused benchmark. render_gate's half-clips move to
    `open_recording` in the steward's post-merge commit.
  - **Dump resume.** The resume identity includes game.json's digest (polygon, offsets,
    phases) and each segment recording's size and mtime, kept in the finished record too;
    decoding is strict, so a missing segment stops the run and never yields a short part.
  - **Base-build dispositions.** A segment clip is `<seg>.mp4`, matched without regard to case
    (`s1.mov` is not one). A trim or corrected copy trains from its own clip on its own
    frames, decoded strictly (a label past its end refuses the build). An unpinned
    labels-only folder fails like any unresolvable set. Held-out, label-less and click-less
    sets are recorded in the store's `sets_left_out`.
  - **051 stays held (Orchestrator).** Its stores were built from linked, reviewed
    detections. They are rebuilt as CLEAN only if the records show a person confirmed each
    detection; otherwise that input is not CLEAN.
- **Scope of the training safeguards (Mark, 2026-12-06, relayed by the Orchestrator).** Mark:
  "I'm not going to do anything nefarious - you don't need to go crazy with all these
  protections!" The safeguards cover two things only: (1) correctness of training and
  evaluation data (the right frames, pixels, labels and scores), and (2) plausible accidental
  paths for held-out labels or pixels into training or selection. Deliberate tampering on our
  own machines, lint and exemption precision, defence in depth, and read-only uses of held-out
  video are out of scope, and reviews judge GO once neither (1) nor (2) remains.
- **Review gate round 14 (2026-12-06): round 13's one in-scope blocker fixed.**
  - **A correction decodes its own pixels.** An own clip (a trim or a corrected `s1.mov` beside
    `s1.mp4`) is one synthetic segment naming its own file, with no made-up frame count
    (`segment_decode.own_clip_segment`). Before, the decoder rebuilt `<stem>.mp4`, so the
    correction's verdicts were paired with the original's pixels. Strict decoding still
    refuses any wanted frame the clip lacks.
  - **Human crops use the shared map.** A folder clip now reaches it (it was skipped), a
    segment set decodes game.json's segments at its game-wide frames (counts checked), and an
    own clip decodes its own file.
  - **Dump resume binds content (Orchestrator's ruling).** Each segment and the probe
    recording (it sets the warp size) enter the resume identity through
    `store_versions.video_identity` (full sha256 once, sampled on reuse), like every builder.
  - Out of scope under the rule above, left as they are: the lint's file-wide render_gate
    exemption, phase detection's signal helpers reopening held-out video, the runtime
    bench's `--dump`, the trainer enumeration's patterns, post-seal list reads, re-attestation
    stability, and `--human-crops-from`'s labels-only skip.
- **Review gate round 15 (2026-12-06): round 14's two data bugs fixed.**
  - **An explicit rotation of 0 is kept.** Both crop builders take the set's own
    `video_rotation` when its manifest records one, 0 included; only a missing value falls
    back to game.json's, and an already upright `combined_rotated.mp4` is never turned again
    (`segment_decode.decode_rotation`). Before, an upright corrected clip inherited game.json's
    -180 in the human-crop build, and the base assembler dropped the manifest's rotation.
  - **A frame basis the clip's name cannot settle is refused.** (a) An own clip that is the
    game's configured whole recording; (b) a `*-raw.mp4` whose frame count is not the
    segments' total, unless verified and pinned (`require_known_basis`). Server count over the
    trainable sets (2026-12-06): no (a); one (b), `chili_dahua_spans`, pinned as verified
    game-wide: its strip f054368 correlates 1.000 with the segments' frame 54368 and 0.852 with
    the raw clip's own frame (127462 frames against 162180). Its five verdicts stay.
  - **The torch tests run.** The suite runs in the environment with torch (the `ml` extra);
    without it 26 tests skipped and hid two stale checkpoint round-trip expectations (fixed).
- **Review gate round 16 (2026-12-06): the rotation belongs to the pixels decoded; the frame
  basis checked on the real sets.**
  - **Rotation.** game.json's segments always take game.json's rotation, whatever the set's
    manifest says (its clip may be an upright `combined_rotated.mp4` recorded at 0); only a
    set's own clip takes its manifest's value (round 15 had applied the manifest's to segments).
  - **Polygon.** The base build uses the set's own polygon from its manifest, as the
    human-crop build does; the name map only when a manifest records none (the Chili Dahua set
    had been given another camera's mask).
  - **Empirical frame-basis check, instead of more synthetic cases.** Every trainable far-label
    set (not held out, with game.json and a person's verdicts) was decoded through the builders'
    own path (`FrameBasis`, `require_known_basis`, `decode_segments`, `decode_rotation`,
    `iter_frames_from_segments`) at up to 3 sampled verdict frames and their neighbours, and
    compared with the strip the labeller saw. Rule: fail below correlation 0.95 or on a frame
    that does not decode; ambiguous when a neighbour matches at least as well. Result: 82 of 82
    pass (71 game, 11 segment; 2 at -180), 231 of 231 samples decoded, every correlation
    >= 0.999. Five sets have a neighbour within 1e-4, each a near-duplicate of the labelled
    frame (mean abs difference <= 0.13), so the pixels are the same either way. 15 sets have no
    game.json and are not trainable. So round 15's remaining synthetic gaps (a start-trimmed
    `combined.mp4` labelled clip-local; the reference-label fallback over a trimmed `*-raw.mp4`)
    hit no real set: every trainable set decodes the frames its labeller saw. Results: per-set file in the
    review hand-off (`r16_basis_check.jsonl`, sha256 cc9aff96...97644).
  - **Those two gaps are refused.** A whole-recording file read as game-wide frames
    (`combined.mp4`, `combined_rotated.mp4`, `*-raw.mp4`) must hold exactly the segments'
    declared frames (`require_known_basis` (b), widened from `*-raw.mp4`); the base build's
    single-file fallback for game-wide labels likewise (`require_whole_recording`). Counted on
    the server (2026-12-06): all 41 trainable sets on a `combined.mp4` match their segments
    exactly; `chili_dahua_spans` (pinned) is the only mismatch; no game missing a segment file
    has any recording, so the fallback is never reached. Neither refusal drops a real set.
- **Mark's decisions relayed by the Orchestrator (2026-12-06):**
  - Human negatives: "(a) Label 2 prior frames": the labelling tool also asks about frames
    f-1 and f-2 when a frame is marked not-visible, so negatives meet the all-3-frames rule.
    A plan (tool, presentation, storage as person verdicts, builder counting) goes to review
    before any code.
  - Human-negative attention checks: "Drop the checks" (Mark, 2026-12-06). The prior-frame
    labelling shows frames neutrally and in shuffled order, but mixes in no known-ball frames
    and refuses no batch on a check score. The plan (`_handoff`, rev 3) costs about 1,204
    keypresses for the 602 anchors that can become negatives.
  - Viewport benchmark: "Only when next used": the flagged numbers stay flagged; whoever
    next relies on the benchmark recomputes it on human-only truth first.
  - The chain-2 eval games stay per-experiment holdouts ("really per-experiment").
- **Known limitation (Orchestrator):** a store with mined hard negatives is NON_CLEAN, so it
  cannot be selected, until mining has a mode anchored on a person's labels. No such mode yet.
- **Static distractors (Orchestrator):** `mine_static_distractors` clears clusters against the
  reference track. `static_distractors.json` now records `provenance: "NON_CLEAN"` with a note
  that it is not a training target, and its one loader (`load_static_distractors`) refuses a
  training caller. No training builder reads it today.
- **Effect on stores built before tonight (Orchestrator: keep the hard-fail):** a store or label file with no `provenance`, or a
  round with no `items_added`, is refused until rebuilt. The gate runs pinned commits, so this
  takes effect only where this branch is merged. Those stores predate the exclusion list and
  would hold listed targets, so they are rebuilt. Trained checkpoints (A, B) are unaffected:
  nothing re-reads their stores at gate time.

---

## 2026-12-05 (e): What ships must also score 0.90 in frame (Orchestrator, applying Mark's 90% rule to the shipping configuration)

A gate pass means two things:
- the full-frame chain passes (the pooled in-frame share is at least 0.90 on the three truth sets);
- before release, the configuration that ships (tracked tiles and stride, as EXP-BALL-75 adopts
  them) also scores at least 0.90 pooled in frame on the same three truth sets.

EXP-BALL-75's "within 2 points of full frame" rule still chooses the speed setting, but it cannot
ship a setting below 0.90.

---

## 2026-12-05 (f): Two information-only gate arms: no learned selector, and the field-of-view price curve (Orchestrator)

Both are CPU re-runs on B's saved detections, scored like every arm. Neither can pass.
- `B_heur`: B's detections through ball_select's in-field confidence heuristic, with no learned
  selector. It is clean by construction.
- `B_selB_z100/z110/z120`: B_selB's trajectories re-planned at `zoom_scale` 1.0, 1.1 and 1.2 (the
  product is 0.90). It shows Mark what a wider view buys in frame, for his judgement against the
  picture he gives up.

---

## 2026-12-05 (d): The rendered frame is the objective for selector and planner work (Mark)

**Mark:** "in the end, I really don't care exactly where the ball is, as long as it is within the
frame that we render."

For every selector and planner experiment, the in-frame share through the product chain decides.
Exact-pick, R15 and rank figures are diagnostics only and never decide an adoption. This
restates the 2026-07-24 (k) principle (viewport match is the objective) for the release-gate
era.

---

## 2026-12-05 (c): The gate's human-only selectors drop the window features unless keeping them wins by more than 0.03 (Orchestrator, applying Mark's "make it work")

The human-only selectors are trained on labelled frames only. Their window features measured the
gap to the next labelled frame, not the next detected frame. B_selB is therefore built both ways
on EXP-BALL-79's folds. The gate uses the window knockout unless the current recipe beats it by more
than 0.03 pooled fold in-frame (EXP-BALL-79, amendment 2). A_selA has no folds and uses the
knockout. Fixed before any fold result.

---

## 2026-12-05 (b): Only B_selB and A_selA can pass the gate (applies Mark's 2026-12-05 decision)

Mark's decision that the release model must be clean end to end applies to every gate model. Only
arms whose detector and selector both trained on clean or human labels can pass: **B_selB** and
**A_selA** (arm A's detector with its human-only selector, EXP-BALL-73). These arms are scored for
information only and never write a PASS flag:
- the current model + v7 (`champion`, the baseline);
- A_v7;
- C + v7;
- B_cal;
- B raw + v7.
Consequences on the server:
- arm A's gate run is skipped only when B_selB passes;
- if B_selB fails, A's run detects once (its rows logged as A_v7, information only) and A_selA
  re-selects those detections and is A's verdict;
- if C is ever needed as a fallback, it first needs a selector trained only on human labels.
(Orchestrator, 2026-12-05.)

---

## 2026-12-05: Release gate: pass on the pooled point estimate; B's gate arm is B_selB, clean end to end (Mark)

**Pass rule.** The 2026-12-04 gate stands as written: a model passes when its pooled in-frame
share over the three gate games (k/n, the point estimate) is at least 90%. The gate scorer had
used the pooled Wilson 95% lower bound instead, which is stricter (about 92% at 600 frames). It now
writes `PASS_<model>` on the point estimate. The Wilson interval is still logged, for information
only.

**B's gate arm.** The release model must be clean end to end, because that is what its signing
attests. Selector v7 was not trained on clean labels (EXP-BALL-73, EXP-BALL-78), so B_cal (B's
scores mapped onto the current model's scale, then v7) cannot ship. **B's gate arm is B_selB**:
B's detections with the selector trained only on human labels on B's candidates (EXP-BALL-78).
EXP-BALL-79's choice rule is overridden before any of its results exist. Its folds still run and
are reported, and B_cal's gate rows are still scored, for information only. Neither B_cal nor B
raw + v7 can pass: the scorer writes no PASS flag for them, so neither can skip arm A's run.

**B's provenance (verified 2026-12-05, recorded in STATUS).** Every annotation in B's training and
validation tiles matches a human-sourced label: 3,001 of 3,001, none unmatched. The checkpoint was
fine-tuned from the public pretrained RF-DETR Small weights.

---

## 2026-12-04: Ship requirement for the ball model: a 90-minute game processed overnight on a laptop without a dedicated GPU, or a recent phone or tablet (Mark)

**Mark's words:** "Ideally I want to be able to run on a laptop without a dedicated GPU, or a
phone/tablet from the past 3 years, and have it process 90 minutes of video 'overnight'."

**What it means in numbers.** Overnight is taken as 8 hours. A 90-minute game at the production
stride (4, 19.47 fps) is about 26,300 detected frames, so the whole pipeline has about 1.1 s per
detected frame on an integrated-GPU laptop, including decode.

**Where the candidates stand (EXP-DEV-1, Iris Xe i7-1270P, best runtime):** the current heatmap
model takes 4.24 s per frame (about 4x too slow). RF-DETR Small, arm B's architecture, takes
10.67 s (about 10x). Windowed scan-and-track detection saves at most about 2x at the accuracy cost
EXP-DEV-1 measured. Neither model meets the requirement today.

**How it applies.** This is a ship requirement alongside the 90% in-frame release gate: a model
ships only if it meets both. The gate keeps measuring the most accurate models (arm B first),
because they show what accuracy is reachable. The shipped model may then need to be a fast model
trained on the accurate model's outputs (the accurate model as the reference model), or the
accurate model run windowed. Both are pre-declared in EXPERIMENTS (EXP-BALL-75, EXP-BALL-76) and
queued behind B's convergence.

**Superseded by Mark's clean-provenance rule (2026-12-05):** no model is trained on another
model's outputs; a fast model is trained on human labels only (hints from a model are allowed only
when a person confirms them). The fast-model option's original wording is kept above for the
record.

---

## 2026-12-04: Release gate for the ball model: the ball stays in the rendered frame ≥90% of active play (Mark)

**The gate (Mark).** A ball model ships only if, on held-out recent Reolink games that were not in
training, during active play only (no warm-up, half-time or post-game), the rendered broadcast
keeps the ball inside the output frame at least 90% of the time. Mark confirms by watching
side-by-side renders. The release waits on this gate.

**How it is measured.**
- **Games (updated the same day).** Three Reolink 7680×2160 games at three venues in normal light,
  none of them in any training set the gate compares (the current detector's store, the current
  selector's 15 games and every clean-label arm's store, checked against the stores themselves):
  Spencerport gold 2 (2026-05-31), Niagara Falls (2026-07-12, Fort Niagara State Park) and Chili
  Vortex (2026-07-06, Parma Town Hall Park). The two July games are newer than every training set;
  they were registered for this (`trainable: false`). Irondequoit (2026-06-15) was the first
  choice and is not used: Mark ruled it out as a hard game because of golden-hour flare.
- **Active play.** The `game_state` halves with `source: human` in each game's `game.json`
  (`active_play_ranges`). A game without human halves is not scored. The July games' halves were
  proposed by the phase detector and confirmed by Mark.
- **Truth.** A time-uniform human sample: 200 frames per game drawn at random (fixed seed) from
  active play, labelled by a person in the far-ball labeler (full frame, no hint) as ball,
  not visible, or out of play. The existing labels cannot be used: they were collected for hard
  frames, disagreements and losses, so a score on them is not a share of time. Not-visible and
  out-of-play frames are reported and not scored.
- **Our broadcast.** The product chain with default configuration: `ball_detect` (the arm's model
  exported to ONNX, interval 4), `ball_select`, `plan_camera`, then the render step's own
  per-frame view (`_frame_view`, default `RenderStepConfig`). No video is rendered for the score.
- **In frame.** The labelled ball centre is projected through that frame's view with the render's
  own cylindrical maps; it is in frame when it falls inside the output image. No inset.
- **Score.** In-frame frames ÷ scored frames, per game and pooled, with a Wilson 95% interval.
  **Pass = pooled point estimate ≥ 90%.** Then Mark watches side-by-side renders (ours above the
  current render) on two or three of these games and confirms.
- **Field polygon.** Mark's polygon for each game. On Chili Vortex the product's own field
  detection found no field (EXP-FIELD-1); that is a product follow-up, not part of this score.

**Why not the existing aim tier.** It scores a nominal 1200×500 box around a camera centre from the
generic tracker (no learned selector), every 8th frame of one five-minute window, against labels
chosen for hard frames. That is a useful relative signal, but it is not the rendered frame and it
is not a share of active-play time.

## 2026-11-27: A person can skip a download that keeps failing (`skipped` file status) (Mark)

**Context.** Since the 2026-08-06 watermark decision (shipped as PR #141), a recording the camera
keeps listing but that never downloads -- corrupt on the SD card, say -- stays `download_failed`.
The downloader only marks a file `abandoned` when the camera confirms it is gone, which is right
("when in doubt, keep footage"), so this file is retried by the StateAuditor every pass and holds
its camera's watermark, and with it the archiving of every later game, indefinitely. The only
way out was editing `state.json` by hand. Mark: "we should also allow marking a download as
'skip' if it continuously fails, using the soccer-cam or TTT UI."

**Decided:**
- **`skipped` is a terminal file status that only a person sets.** It records a deliberate
  decision to give up on footage, so it is never set automatically -- that is what `abandoned`
  is for, and #141's rule for it is unchanged. The file entry records `skipped_at`, `skipped_by`
  (`"dashboard"`, or the TTT user later) and an optional `skip_reason`, and sets `skip=True`.
- **It is settled everywhere #141 asks "settled?"**: in `SETTLED_FILE_STATUSES` (so the
  watermark passes it, and with it the archive guard); `skip=True` keeps the StateAuditor and the
  poller's discovery/reconcile passes from re-queuing it; the DownloadProcessor refuses a skipped
  file still in its queue and its retry-exhaustion hook never overwrites one. The rest of the
  group combines without it (`is_ready_for_combining` already ignores `skip` files). The status
  sets moved from `camera_poller.py` to `models/directory_state.py` (unchanged contents, split
  into `DOWNLOADED_FILE_STATUSES` + `GAVE_UP_FILE_STATUSES`) so the download processor and the
  dashboard can share them without importing the poller.
- **One core function, two callers.** `video_grouper.models.directory_state.skip_download(
  storage_path, group_dir, file_path, by, reason=None) -> SkipResult` validates and writes under
  the state file's `FileLock`, and raises `SkipDownloadError` (a `ValueError`) on an unknown
  group/file, a missing `by`, a file that already downloaded (nothing to give up), one that is
  downloading right now, or a group already past download. Re-skipping is a no-op that keeps the
  first record. The dashboard's `POST /downloads/skip` calls it; the TTT command will call the
  same function. `list_stuck_downloads(storage_path)` is the matching read.
- **A skip wins over a stale in-memory copy.** `DirectoryState` saves rewrite the whole file map,
  and the download processor holds one for the length of a download, so a skip made meanwhile
  was silently reverted by the next sibling save. Saves now read under the lock and adopt any
  on-disk `skipped` entry. Nothing un-skips a file today; a future "un-skip" must clear the
  on-disk entry itself.
- **Repeated failure is recorded on the file** so the dashboard can show it without logs:
  `failed_attempts` (+1 per exhausted retry round, i.e. per `on_item_permanently_failed`, and only
  when the file is `download_failed` -- a round that never tried a download, such as low disk,
  is not a failing download and must not offer a Skip), `error_message` + `last_failed_at` (per
  failed attempt).
- **A skipped file is out of the game video, even with bytes on disk** (added 2026-11-28 after
  review). A download that stopped short leaves its partial file behind, and combine and corrupt
  recovery pick inputs from the folder, so both leave out `skipped_file_names(group)`; and the
  group's first file -- video time 0 for parent event-tap anchors -- is the first one not
  skipped. A skip that lands while the downloader is probing the camera is caught right after it
  marks the file `downloading` (that save adopts the skip); one after that is refused. A skip
  reason is capped at 200 characters by `skip_download` itself, not only by the form.
- **The error is the camera's reason, not "Download failed for <name>".** `download_file` keeps
  returning a bare bool for its callers; `Camera.last_download_error` carries why (HTTP status,
  short read, timeout, disk full, the Baichuan error...), cleared at the start of each download
  and set on every failure path in `dahua.py` and `reolink.py`/`reolink_download.py`. Reolink's
  helpers run in a worker thread on their own loop and return bool/None, so they leave notes in a
  `ContextVar` collector the camera reads after the call, rather than changing every helper's
  signature. With no reason set the processor stores "the camera reported a failure with no
  reason". A person deciding to give up footage for good should see the cause, not the file name
  repeated back.
- **Dashboard UX:** a "Downloads that keep failing" section lists files that are
  `download_failed` (or `pending` after a failed round) in groups still downloading, with
  camera, group, recording time, rounds, last error. Skip is two steps -- a confirmation page
  that says what is given up (and takes the reason), then Confirm skip -- because the dashboard
  reloads every 10 s and would reset an in-table confirm control. Result messages travel as an
  unguessable token, not as text in the URL.

**Trade-off:** a skip is one-way from the UI. That is intended -- it is the person's statement
that the footage is gone -- and the confirmation page says so before they commit.

**Files:** `video_grouper/models/directory_state.py`, `video_grouper/models/recording_file.py`,
`video_grouper/task_processors/download_processor.py`, `video_grouper/task_processors/camera_poller.py`,
`video_grouper/web/auth_server.py`, `video_grouper/web/static/soccer-cam.css`,
`video_grouper/web/preview.py`, `tests/test_skip_download.py` (+ cases in the poller, auditor,
archive, download processor and dashboard tests).

---

## 2026-11-26: Product behavior for the game-day loop with team-tech-tools (Mark)

**Context.** Reading the code of both repos and a full local run of TTT `development` found the loop
from recording to shared reel broken at several joints. Verified on soccer-cam `main`:
`ScheduleService.find_game_for_recording` skips any TTT game without `start_time`, and TTT never
sets one, so the "TTT schedule is authoritative" branch of `MatchInfoService` never matches and
every recording falls back to direct TeamSnap/PlayMetrics; `TTTReporter.auto_match_video` then
sends TTT only `team_id` + `video_url` + `recorded_at`, so TTT re-guesses and also misses. Moment
clips are cut from the trimmed panorama (`get_trimmed_video_path` → `*-raw.mp4`) and highlight
reels from `combined.mp4` (`find_combined_video`). Heat moved from TeamSnap to Byga (Google
Calendar) in 2026-11; soccer-cam has no calendar source (`icalendar` is a dependency imported
nowhere).

**Decided:**
- **Matching** stays date/time against the schedule (the existing `select_best_game` logic). TTT
  games will carry a real `start_time`; when soccer-cam has matched a TTT game it reports **that
  game** to TTT instead of letting TTT re-match from the recording time.
- **Calendar feeds (Byga / Google Calendar / iCal)** are supported in **both** repos: a TTT
  schedule provider (the authoritative path), and a soccer-cam fallback source alongside
  PlayMetrics/TeamSnap for camera owners not using TTT.
- **Moment clips and highlight reels are cut from the broadcast (ball-following) view**, not the
  180° panorama. Clip requests already prefer the processed video
  (`recording_locator.find_processed_video`); clips and reels follow the same rule, mapping times
  onto the processed (trimmed) timeline.
- **Reel rendering**: the soccer-cam install of the team's camera manager — the one that recorded
  the game — renders any reel a team member builds, not only reels created by its own account
  (TTT's claim is currently creator-only).
- The team-tech-tools side of the same loop (guardian access, the Moment Tagger, onboarding,
  public share links) is decided in that repository.

**Implemented 2026-11-27 (clips + reels from the broadcast view).** Reels are cut by
`highlight_reel_processor.reel_source_for`: the broadcast `<slug>.mp4`, falling back to the
trimmed full-field `<slug>-raw.mp4`; game clips a coach cut from the full-field upload
(`video_type="full"`) come from `<slug>-raw.mp4`. Moment clips come from the broadcast once it has
rendered (`recording_locator.broadcast_for_raw`). Finding: reels were cut from `combined.mp4`,
which is **untrimmed**, while every clip offset is on the trimmed timeline (moment clips are
placed from each tag's trimmed offset in `ClipDiscoveryProcessor`; game clips are cut on the
uploaded game video), so reel clips landed early by the length of the trimmed-off pre-game
footage. `combined.mp4` is no longer a reel source; a reel whose recording has no trimmed video
yet reports a blocker and waits instead.

**Clip requests follow the same rule (2026-11-28, #175).** The entry above says clip requests
"already prefer the processed video"; they did, but with no broadcast they fell back to
`combined.mp4`, so on an install without a broadcast render every requested clip started early.
`ClipRequestProcessor` now uses `recording_locator.trimmed_raw_for` + `ready_broadcast_for`, the
same pair reels use: the finished broadcast, else the trimmed `<slug>-raw.mp4`, never
`combined.mp4`. A request whose game has no trimmed video yet is left pending and unclaimed (the
work source has no "blocked" verb for clip requests) and is cut on a later poll.

---

## 2026-08-17: Non-uniform camera warp DECLINED for image quality; the mesh READ is adopted as a calibration input

**The proposal.** The Duo 3's 257×257 VPE warp mesh can now be read, modified, written and verified
at runtime. Proposal: resample the panorama non-uniformly (magnify the far field, compress the
near) to buy far-ball detail geometrically, upstream of the confirmed 20 Mbps encoder ceiling.

**Decision: do not write a mesh for image quality.** Measured on the archived factory dump
(`F:\archive\duo3_stitch\dumps\lut\lut_vpe0.bin`): the horizontal source-sampling rate over the
field band is 0.63–1.04 source px per destination px, so the far field is **already upsampled** and
**≤4%** additional real sensor detail exists anywhere in the band. A mesh cannot create angular
resolution the lens and sensor did not deliver; the 4 px far ball is a 60–76 m optics problem.
Separately, the proposal's geometry is inverted: on a sideline mount the far touchline occupies only
the centre ~42% of the panorama (`world_geometry.py:115-117` enforces far_w < near_w for every
accepted polygon), so the hardest ball sits at the seam and edge magnification is spent on the near
corners.

**Decision: adopt the mesh READ as a per-camera calibration artifact.** The same measurement shows
the delivered panorama is already non-uniform (1.65× horizontal magnification swing) and already
locally anisotropic (0.88:1–1.52:1, a 1.72× aspect swing), while the renderer assumes columns are
linear in azimuth (`cylindrical_view.py:4-5`; `render_src_hfov_deg = 180.0`) and `world_geometry`
fits a planar homography whose reprojection gate is documented as catastrophe-only. That is an
unmodelled position-dependent error carried **today**, independent of any mesh write, and a
candidate mechanism for the ONE BUG CLASS's structurally wavy expectation field.

**Consequences.**
- Reading/storing the mesh, and making the renderer + planner consume the measured profile instead
  of a flat 180°, are funded as **correctness work** with no camera write and no retraining.
- Any future mesh write must ship atomically with `stitch_remap` recalibration, polygon
  re-confirmation, and a mesh-aware image↔world map — a write with a stale homography passes every
  existing guard and returns silently wrong metres.
- A production mesh must be the factory mesh **composed** with a redistribution, never
  `Lut2D.from_mapping` from scratch: the factory mesh *is* the per-unit stitch calibration.
- "Isotropic everywhere" (2026-06-26) is **upheld and extended**: a projective/Möbius mesh is still
  aspect-distorting, and cannot produce interior magnification anyway (monotone derivative), so it
  is the wrong function family for this field geometry.
- Encoder-side pixel reallocation remains a real but separable hypothesis; pursue it via
  `firmware/encoder-roi-qp-per-game`, which buys it with zero geometry change.

Full evidence, citations and the migration order: `training/docs/NONUNIFORM_WARP_DESIGN.md`.

---

## 2026-07-24 (s): FACTORIZATION SUPPORTED — one shared bow curve x per-game scalar (+ yaw phase); frame-weighted contamination; the one-bug-class appendix (Mark, three directives)

**1. Factorization test (run before composing, cached data):** normalizing each
game's ratio field by its median and overlaying: shape correlation 0.776 over
shared x-bins; bins 1/3/5 align at 0.83/0.82, 1.92/1.83, 0.90/0.85. The residual
is the PEAK POSITION (SPC's bow peaks one bin right of Pittsford's) — exactly what
per-game yaw does to a shared projection bow; FAIR's single band sits ON the bow
peak, explaining part of its 2.54. **Interim fix: one shared bow curve + one
per-game scalar (+ optional yaw phase), deployable in days; per-game scalars =
the fleet-audit deliverable; ray-geometry remains the durable fix that DERIVES
the curve instead of fitting it.**

**2. Frame-weighted contamination (addendum to (r).2):** Pittsford's worst third
is frame-CENTER (rel 1.83 at the bow peak, absolute ~2.8) — where play
concentrates. Weak size-conditioned viewport rows are even MORE expected than the
median 1.74 implies.

**3. The verdict's mechanism appendix frames ONE BUG CLASS, five anomalies** —
FAIR collapse, Pittsford bow, SPC ±35%, the DEPTH-CAL cross-game collapse, and
EXP-66's residuals — one fix path (interim curve+scalar → ray-geometry), with a
3-game certification set including a Dahua row (SPC, FAIR-scale-error, Pittsford).
A measured bug class, not a fifth story.

---

## 2026-07-24 (r): Verdict-eve hygiene — clock provenance annotation + the asymmetric viewport-tier read (Mark, two directives)

**1. Clock provenance:** the fleet ran ~2.2 h slow all day; the laptop was
NTP-corrected at ~16:20 true; the server stays UNSYNCED until tonight's pkls are
banked (a mid-pipeline clock jump is how a checkpoint-skip or staleness check
misfires). The composed verdict header carries one line stating the offset and
which box produced which artifact. Ordering-provenance (pre-statements before
numbers) is proven by git history, not wall clocks — nothing is contaminated.

**2. Asymmetric viewport-tier read, pre-stated:** the geo/norm Pittsford dumps
were produced with the BROKEN RULER (the same contamination that took FAIR argmax
0.25 → 0.02). Therefore: **weak geo/norm viewport rows = CONFIRMATORY, saying
nothing new; parity-with-ctrl despite the broken ruler = SURPRISING** — the
tracker's temporal machinery absorbing size-conditioning damage, a (k).2-flavored
measurement about what the pipeline consumes, worth its own entry. This sentence
exists so the top-tier read neither over- nor under-weights rows carrying a known
upstream defect.

---

## 2026-07-24 (q): FAIRPROBE branches pre-stated BEFORE the probe lands + the operator-diversity reading (Mark)

**Branches for cands_fairprobe_mg_geo (geo, FAIR band, geo-scale 2.54):**
- **(a) geo ≈ ctrl on corrected-ruler FAIR** → the SPC gain is genuinely
  venue-local (position-prior residue survives ruler correction). Channel arc
  CLOSES; ray-geometry fix still funded for eval integrity, #19, and the
  DEPTH-CAL replacement — but not sold as recovering the +0.30.
- **(b) geo decisively WORSE still** → residual transfer failure beyond both the
  ruler and mechanism stories; veto stands, and a FIFTH mechanism version is owed.
- **(c) geo ≥ ctrl with gains in HARD-type frames** → SIZE CONDITIONING IS REAL
  AND RULER-GATED. The Phase 2 story inverts: the channel was never the problem,
  the analytic expectation under it was. Adoption REOPENS, strictly gated on the
  ray-geometry fix + the ratio audit as per-game acceptance — and the (j) veto
  lifts for this arm via the pre-stated EXP-71 instrument-failure path.

**Scope caveat (carried from (p)):** branch (c) on a one-band probe is DIRECTION,
not certification — certification is the ray-geometry fix evaluated fleet-wide,
with FAIR-scale-error as the adversarial fixture.

**Operator-diversity reading (goes in the verdict regardless of branch):**
"venue-local gain" is not fatal for THIS operator. The fleet self-covers (LOO-NN
median 0.42), so a channel that helps on covered geometry plus a ruler that
transfers by construction may be shippable for our deployments even if it never
generalizes to a new operator — that boundary is the operator-diversity axis
already on the roadmap, and tonight's numbers are read against it, not against an
abstract generalization bar.

---

## 2026-07-24 (p): REFRAME — the headline is SPC's ±35% symmetric bow: the interior expectation model is structurally wavy on EVERY game; yaw is the AMPLIFIER, not the root cause (Mark, four directives)

**1. (o) reframed.** SPC — a straight-on rig — carries ratio LEFT 0.66 / CENTER
1.34 / RIGHT 0.73: a ±35% bow on the best-behaved instrument we have. The interior
expectation model (sparse trace, exactly interpolated through a curved projection)
is structurally wavy EVERYWHERE; FAIR's yaw only amplified it to 2.5x in one band.
A yaw-only fix leaves ±35% on every game.

**2. The durable #19/geometry fix (designed post-verdict change):** expected size
from RAY GEOMETRY (camera pose + lens model → elevation → distance per pixel),
with the polygon as a SCALE ANCHOR only — never trace-interior interpolation. The
spatial self-check field absorbs residuals; it must not be asked to absorb the
model.

**3. Unified-mechanism test (tonight, cached dumps, zero GPU):** correlate
geo-vs-ctrl per-position deltas on SPC against the measured ratio field. If the
channel's gains sit where the ruler is most wrong, the learned channel was a
LEARNED CORRECTION to a broken analytic expectation — one mechanism unifying
EXP-67's "position prior," the SPC +0.30, and the FAIR collapse — and fixing the
ruler may recover part of the gain with no channel at all. Result goes in the
composed verdict.

**4. Scope labels:** the band-corrected FAIR re-dump is a MECHANISM PROBE (one
band, one game), never a deployable config. The composed verdict presents the
mechanism story as its four-version sequence — memorization → size-endorsement →
ruler error → structurally-wavy expectation model amplified by yaw — with this
entry marked CURRENT.

---

## 2026-07-24 (o): Attribution closed — CAMERA YAW through the cylindrical pano; the world model is an EXACT trace interpolator, so all projection error is INTERIOR; #19 self-check must be spatial, not scalar

**Mark's rig knowledge decides (b):** the FAIR camera is not straight-on — slightly
turned RIGHT. Evidence assembled: (1) my small-field claim is WITHDRAWN — FAIR's
GT spans one narrow x-band (3583–5137, a single passage), so it cannot
discriminate; the 60 m arithmetic assumed a symmetric perspective that a yawed
cylindrical projection does not provide. (2) SPC — the "sane" instrument — shows
the expectation field is spatially rough even there: ratio LEFT 0.66 / CENTER
1.34 / RIGHT 0.73. (3) The world model reproduces the traced polygon with ZERO
residual at every knot (exact interpolation, not a fit) — so misfit CANNOT show
up at the trace; it all lives between the near/far lines, exactly where balls
are. A yawed camera bends the interior depth progression; the trace has no way
to encode it.

**Consequences:**
- **Expected size is only locally trustworthy near where it was measured.**
  Tonight's gates remain valid AS MEASURED: each instrument's ratio was taken in
  its own GT band, which is where its eval lives (FAIR band = 2.54; SPC band =
  0.78). No fleet-wide constant exists to correct with.
- **#19's self-check must be SPATIAL, not one scalar:** a low-order scale field
  (e.g., linear-in-x per depth band) fit from confident track detections. One
  scalar would fix FAIR's band and break another region.
- **No geometry code change tonight** — attributed ≠ fixed; the durable fix
  (yaw-aware or dewarped-space geometry) is a designed change, post-verdict.
- The (m).4 corrected re-dump becomes: geo plane scaled by the MEASURED BAND
  ratio (2.54 in FAIR's GT band) — now an attributed correction (projection
  error measured in the exact region the instrument reads), branches unchanged.

---

## 2026-07-24 (n): Ratio is a DISCREPANCY ALARM, not a polygon gate — attribution protocol + results (Mark, five corrections to (m))

**Corrections to (m):** (1) polygon re-fit and FAIR re-dump STOPPED — the trace is
human-confirmed correct, so a ratio≈1 polygon acceptance gate would REJECT correct
traces and drive the editor loop to absorb a model bug into the ground-truth store.
The ratio is an alarm until attributed. (2) Fixture renamed **FAIR-scale-error**
(was FAIR-badpoly) — still the #19 certification input (the prior must survive a
2.5x ruler error regardless of origin), but the name must not assert the polygon
was wrong. (3) The corrected re-dump happens only after something actually CHANGES
(code fix or field-size parameter); the (j) veto re-read waits for it; the (m).4
branches still apply, gated on attribution.

**Attribution results (three cheap tests, in order):**
- **(a) units/warp bug: CLEAN.** All three eval games: warp.scale=1.000, local
  scale at the GT median = 1.000 (7680x2160 native panos, no resample). The
  expectation path has no band/source confusion — and therefore the TRAINING geo
  planes carry no shared code bug.
- **(c) measurement bloom: CLEAN.** Eyeball crops with a 10-px ruler: FAIR's GT
  ball at y=460 is ~12 source px exactly as blob_diameter reports (players
  near-scale); SPC's at similar expected size is ~5 px. The observation is honest.
- **(b) field/geometry assumption: THE LIVE HYPOTHESIS.** FAIR's imagery at
  "far" polygon positions is near/mid-scale — consistent with the real field being
  much shorter than the homography's assumed dimensions (or an equivalent
  geometry-parameter error). Mark to confirm from memory whether 06.06 was a
  full-size pitch; goal-width-in-px cross-check available. If confirmed: per-game
  field size becomes a game.json parameter, settable in the editor, and the fleet
  ratio audit becomes the attribution instrument (clusters by venue = field-size;
  residual outliers = trace errors).

---

## 2026-07-24 (m): The ruler was broken — FAIR is a 2.54x GEOMETRY-SCALE error on a CORRECT polygon trace; FAIR-badpoly frozen as the #19 certification fixture; #19 respecced as a TRIPLE; branches pre-stated (Mark, five directives + trace verification)

**The finding under (l):** observed/expected true-ball size on the eval games:
FAIR **2.54** (IQR 1.94–2.72), SPC 0.78, Iron 1.07. Both size-conditioned arms were
handed a ruler 2.5x off at eval — the true ball reads "too big" and is suppressed;
wrong-sized junk reads "right." That is why the persistence filter could not rescue
them (it removed the furniture; everything correctly-sized was still suppressed) and
why unconditioned mg_ctrl alone survived. **Mark re-verified the 06.06 polygon TRACE
is correct** — so the error is STRUCTURAL (the geometry model's scale assumption for
this field), not a drawing error: visual confirmation is proven insufficient, and no
re-trace can fix it.

**1. FAIR-badpoly frozen** (G:\ballresearch\geodet\fixtures\fair_badpoly: the three
arm dumps + README): a real 2.5x ruler error is irreplaceable as a test input — the
standing certification fixture for every size-conditioned lever.

**2. Fleet-wide size-ratio audit (CPU, tonight):** observed/expected per game from
size-carrying candidate dumps (the reference model jsonl carries NO size — coverage limited to
cached dumps tonight; decode-based completion queued). Consumers: (a) quantifies the
training stores' ruler noise — the geo/norm checkpoints trained on UNAUDITED
polygons, caveat recorded; (b) gates Pittsford + every size-conditioned viewport row
before it is read; (c) becomes the metric acceptance gate in build_field_geometry.
**Every size-conditioned number is reported alongside its instrument's ratio**
(SPC=0.78: the +0.30 was measured under a 22% ruler error).

**3. #19 respecced as a TRIPLE:** geometry-derived size prior + static-persistence
filter + **online scale self-check** (one scalar fit from observed-vs-predicted
sizes on confident track detections). Analytic priors inherit polygon/geometry error
1:1 — the self-check converts a catastrophic failure into a startup transient.
Certified on FAIR-badpoly.

**4. FAIR corrected re-dump branches, pre-stated before running** (offline
self-check form: geo re-dumped with --geo-scale 2.54; norm re-dumped at
target-width 5120/2.54 ≈ 2016):
- (a) corrected ≈ ctrl → pure ruler artifact; the (j) veto LIFTS for that arm;
  EXP-71-family tag on the row.
- (b) corrected still worse than ctrl → residual transfer failure; veto STANDS.
- (c) corrected BETTER than ctrl → size conditioning is real and polygon-gated;
  the fleet ratio audit becomes the adoption gate. Branch (c) is live given SPC's
  +0.30 under a 22% error.

**5. The composed verdict presents the mechanism story as its SEQUENCE**
(memorization hypothesis → size-endorsement → ruler error), and all
size-conditioned viewport rows are ratio-gated before being read.

---

## 2026-07-24 (l): FAIR autopsy corrections — size-ENDORSEMENT is the shared mechanism; #19 respecced as a PAIR; hn4's FAIR anchor re-attributed; (j)/(k) composition pre-stated; FAIR annotated not demoted (Mark, five directives)

**1. Record corrected — the norm collapse kills the analytic-vs-learned framing.**
(j).2 attributed geo's FAIR collapse to LEARNED-prior memorization and framed #19's
analytic prior as the fix. mg_norm — fully analytic scale normalization — collapsed
identically (0.040), so the mechanism is SIZE-ENDORSEMENT, shared by both: any
conditioning that strengthens "correct-sized blob" promotes ball-sized static
furniture (the (1637,470) object: rank-0 in every arm's top-24, 400/400 frames;
35/40 of geo's flips land on it, x-spread 7 px). **#19 ships only as a PAIR:
geometry-derived size prior + static-persistence filter, certified on the FAIR
window — the row that killed geo and norm.** Third instance of the
size-is-not-a-discriminator lesson (ball/head, ball/furniture); temporal context is
the discriminator each time.

**2. Static-persistence filter funded NOW** — CPU, model-free, dump-level:
near-zero positional variance across frames = furniture, down-weight it in
candidate lists. Validated same-day by re-running the FAIR paired read on all three
arms' cached candidates with the filter applied. It helps ctrl too (the object is
rank-0 in ctrl's top-24) and generalizes to every venue's furniture where
per-venue hard negatives never will.

**3. hn4's FAIR anchor re-attributed:** hn4 trained on 06.06 — its 0.726 memorized
THAT EXACT OBJECT as background. Object-level self-leak, unavailable to any
deployed model on an unseen venue. **0.253 (mg_ctrl) is the honest cross-venue
baseline on a furniture venue.** The mg arms must not be read as a regression
against a fake reference.

**4. (j)/(k) composition, pre-stated before the viewport rows land:** (j)'s veto
blocks promotion WITHIN the detector tier; viewport/human rows sit above and decide
finally in either direction. If tonight's viewport rows exonerate a vetoed arm,
that is the pre-stated (k).2 outcome — divergence entry, viewport wins — not a
surprise.

**5. FAIR argmax: ANNOTATE, don't demote.** It is now understood as the
static-distractor robustness row (as Iron is glare). It caught a real product
failure and is the certification row for the #19 pair. Demoting instruments that
deliver unwelcome results is the anti-pattern; this one delivered exactly what it
should have. (Composer: FAIR keeps full decisive standing, gains the annotation.)

---

## 2026-07-24 (k): VIEWPORT MATCH IS THE OBJECTIVE — standing principle, pre-stated before the composed verdict (Mark)

Detector confidence/argmax are upstream proxies — the tracker and planner post-process
scores, so a model with worse detector numbers can produce better viewports, and that
model WINS. Operational consequences, pre-stated:

1. **Detector rows may VETO, never PROMOTE.** A decisive regression (tonight's FAIR
   collapse) poisons the tracker's input and disqualifies; but adoption of any arm/lever
   requires the viewport rows, not just clean detector rows. compose_verdict's language
   amended to match: a decisive detector win with no regression reads "detector rows
   favor X — NOT sufficient for adoption."
2. **On a decisive detector-vs-viewport CONFLICT (worse argmax, better viewport capture),
   the viewport rows win** and the conflict gets an EXPERIMENTS entry — that is a
   measurement about what the pipeline actually consumes, not noise.
3. **Every future lever states at proposal time how it plausibly moves VIEWPORT capture**
   (the (j) funding rule, tightened): "improves argmax" is not a consumer. This is why
   stoppage-HOLD is day-one #1 — it attacks the labeled viewport failure directly and
   detector metrics can't even see it.
4. **Labeling economy: viewport-capture eval coverage** (more games, tracker-port noise
   bands, viewport label sets) **outranks detector-instrument enrichment** — invest
   clicks where the objective is measured.

Caveat so the principle doesn't overcorrect: detector rows aren't worthless — they're
DIAGNOSTIC (when a viewport fails, ceiling-vs-argmax-vs-tracker attribution tells you
which stage broke, exactly like the near-autopsy did). Instruments for debugging, not
objectives for adoption. Tonight's composed verdict already conforms — the geo veto
stands either way and the top rows were always viewport — but writing this now means
the next close call inherits the priority instead of relitigating it.

---

## 2026-07-24 (j): Directional-conflict disqualifier + transfer findings + guard rule + stoppage-HOLD elevated (Mark, four directives BEFORE the composed verdict)

**1. (g) amendment — decisive regression VETOES decisive gain.** A DECISIVE
regression on any primary-family instrument row disqualifies the arm regardless of
decisive gains elsewhere — transfer failure outranks in-distribution gain. Without
this, the mechanical first-decisive-row walk would crown geo on SPC's +0.30 before
ever reaching FAIR's collapse. compose_verdict now scans ALL non-stress rows:
regressions veto, wins crown only when no regression exists.

**2. Transfer findings (recorded for the verdict + the roadmap):**
- **Geometry DISTANCE does not predict geo-CHANNEL transfer.** The FAIR-6k argmax
  collapse (0.253 → 0.040) happened at d=0.43 — inside the interpolation zone
  (fleet LOO-NN median 0.42). The learned channel memorizes finer structure than
  the 10-pt descriptor captures; distance-stratified rows are UNINFORMATIVE for
  channel-transfer questions.
- **Paired implication for #19 (geometry-derived depth prior):** SPC's +0.30
  proves the geometry signal is real and worth capturing; FAIR's −0.21 proves the
  capture must be ANALYTIC (computed from the polygon at inference, transfers by
  construction) not LEARNED (a free channel the net can memorize per-rig).
  mg_norm's table — analytic scale normalization — is the confirmation read of
  this principle.

**3. Standing rule — in automated chains, WARNINGS DON'T EXIST.** Every guard
hard-fails or it isn't a guard. This is the third bite of the first-window trap
and the second past an existing soft guard (the 10%-coverage WARNING printed into
a log no chain reads). eval_detector now refuses to truncate an explicit span;
SPC-134's coverage warning on default runs is pre-declared continuity behavior,
not a violation. Also added to CLAUDE.md Task Execution Rules.

**4. Stoppage-HOLD is day-one item #1 under EVERY pattern** (amends (g)'s day-one
plans): 56% of divergence frames are stoppage sweep, it is planner-side and
CPU-only, and it was quantified by one evening of labels. Likely the largest
single viewport-capture gain available — and viewport capture is the product.

---

## 2026-07-24 (i): IRON-18k demoted to GOLDEN-HOUR STRESS row; SPC-FULL (1,351 GT / 119 ev) becomes the primary detector instrument — amended MID-VERDICT by Mark, grounded in pre-existing evidence

**The change:** Mark (07-24, before the composed read): "Pick a different holdout than
Irondequoit — that game is always going to be bad, because of the golden hour issue…
that golden hour footage is giving us a lot of false negatives." HIERARCHY becomes
spcfull > spc18k > spc > fair; iron18k stays in the table as a stress row (full stats,
never decisive) — same treatment as SPC-134's stress status. SPC-FULL = the whole
frozen SPC label pool (1,351 GT / 119 events, 3.2x SPC-18k's events), explicit full
span, zero new clicks.

**Why this is NOT outcome shopping, stated plainly:** the demotion lands hours after
IRON-18k read geo-negative, which is exactly the situation pre-registration exists to
prevent — so the grounds must be independent of the result, and they are: GAMES.md
(2026-07-12) and EXP-BALL-43/45 had already established Iron 06.15 as "the only pure
lighting case" — ~18:28 mid-June kickoff, low sun backlighting the far half, the ball
frequently NOT EVEN A CANDIDATE, detector ceiling ~0.35. An instrument whose far
misses are dominated by glare-impossible balls measures lighting robustness, not the
ranking quality Phase 2 tests; making it primary on event count alone (07-23) ignored
our own documented finding. Transparency safeguards: (1) both walks reported — under
the old hierarchy Iron's row read ZERO (not decisive either way), so the walk
continued to the same downstream rows; the amendment is strictly additive, it does
not flip any decisive row that existed. (2) The power table's block-power row was
measured @IRON-18k and is now VOID; re-measure @SPC-FULL before any pattern-4
"powered null" claim. (3) Iron remains the designated instrument for the future
lighting-robustness track (tone-normalization / golden-hour data work).

**Same-day addendum — SPC-FULL WITHDRAWN, primary = SPC-18k:** the three spcfull
dumps scored EXACTLY the SPC-134 window: eval_detector's `--max-frames` (default
6000) silently re-truncated the explicit 0..1e9 span back to the first window —
the EXP-BALL-71 trap has a second jaw, one layer down. The coverage guard printed
its 10%-coverage WARNING and no chain read it: a guard that warns instead of
failing is not a guard (eval_detector now HARD-ERRORS when an explicit span would
be truncated; raise --max-frames to cover the span). A true SPC-FULL costs ~5x an
18k eval (~3.5 h/arm on the 1060) and is NOT funded for this verdict: the geo
pair already has a DECISIVE row (FAIR-6k argmax, geo 0.040 vs ctrl 0.253,
p=0.01/pm=0.004 — cross-venue ranking collapse with ceiling intact, exactly
EXP-BALL-67's pre-registered single-rig-prior failure mode, now shown
multi-rig-trained on an unseen rig), so primary-instrument power for a null is
moot for that pair. If the norm pair lands all-zero, re-measure power @SPC-18k
via power_sim on the Phase 2 dumps (analysis-only, no GPU) before composing any
pattern-4 language. The three invalid spcfull pkls are deleted; the 134-row
numbers they produced live on legitimately as SPC-134.

---

## 2026-07-23 (h): Pittsford-human row COMPOSITION (56% stoppage frames) + stoppage-HOLD planner lever — pre-stated BEFORE the Phase 2 verdict

Mark labeled all 560 Pittsford views the evening they were built and reported the dominant
failure: **frames where neither viewport was right were mostly STOPPAGES** (throw-ins, goal
kicks, substitutions). The labels confirm and sharpen this — of the 7 divergence segments,
4 (282/500 frames, 56%) have near-static GT (focal swing ≤400 px) while the champion swept
1,100–2,200 px; in segs 0 and 5 GT moved <80 px while our camera swept 1,200–1,900 px (seg 5:
the reference model wandered too, 1,410 px). In ALL 7 segments the champion's swing exceeds GT swing.

**Consequence 1 — instrument caveat (pre-stated now, before any eval pkl lands):** the
Pittsford-human row is a FAILURE-MODE instrument dominated by planner demeanor during
stoppages, which is SHARED ACROSS the three detector arms. Expect it to under-discriminate
mg_ctrl/mg_geo/mg_norm; an arm tie on this row is composition, not evidence that the
geometry channel does nothing. The row still ranks what it was built to rank — product
viewport vs the app's framing on the held-out Dahua game — and its hierarchy-#1 position stands for
that purpose.

**Consequence 2 — product lever (Mark's proposal, adopted as the first post-verdict PRODUCT
candidate on either verdict pattern):** *hold the camera where the ball was when play
stopped.* Planner/tracker enters a HOLD state on ball-track loss/stop (last confident ball
position, no candidate-chasing; resume on confident reacquisition) — folds into the
state-dependent Viterbi miss-cost work (the miss-state IS the stoppage state). Zero new
labels needed: the 560 Pittsford views + frozen viewport sets already score it — segs 0/1/5
(~226 frames) are the direct headroom estimate. This lever is ARM-INDEPENDENT and does not
touch the Phase 2 detector question.

---

## 2026-07-23 (g): PRE-COMMITTED Phase 2 ACTION TABLE (written before any number exists) + Viterbi benchmark decision + detector-arc close condition

**The table binds: outcomes argue for themselves after the fact, so the next step is decided
NOW.** Read basis: ceiling + viewport (G1), event-CIs, geo-vs-NORM as the mechanism
comparison, 05.30 = within-family probe, Pittsford human rows = cross-camera arbiter.
Cross-cutting rule: any arm that regresses SPC/Fairport (primary-family) ceiling/viewport
vs ctrl is DISQUALIFIED regardless of Dahua gains.

| # | outcome pattern | decided next step |
|---|---|---|
| 1 | norm ≈ geo, both beat ctrl cross-family | **Ship fixed per-camera `target_width`** (simplest mechanism); **CLOSE the channel** — extra input buys nothing over rescale |
| 2 | geo > norm cross-family AND on the 05.30 within-family probe | Channel encodes continuous geometry → **adoption path**: full-recipe retrain (human crops + mined negs) + viewport gate; rectification stays deferred |
| 3 | geo > norm on cross-family rows ONLY (within-family flat) | **Family-ID binary confirmed — NOT adoption.** Treat as norm-equivalent → ship target_width; family-ID follow-up only if a cheaper mechanism question matters |
| 4 | nothing separates (all arms ≈ equal transfer) | **Geometry arc CLOSES like encodings** (direction + zero benefit); GPU → tracker/selector track |
| 5 | ALL arms collapse on Dahua (incl. ceiling) | **Data/label problem, not architecture** — reference-label quality audit first; only Pittsford HUMAN rows may support any claim; no adoption decisions from reference-label-scored rows |
| 6 | ctrl ≥ geo/norm (mechanisms hurt) | **Hard close** of geometry conditioning; interference recorded; tracker/selector track |

**Viterbi/benchmark collision — DECIDED: pull the near-scramble batch forward (~100 clicks).**
Rationale: the miss-cost experiment targets near-scramble events specifically; GT v1's
viewport sets were sampled on general swing/divergence and under-sample exactly that failure
mode — tuning k against v1 alone invites tuning-to-noise on the target phenomenon. The
near-scramble frames are minable from CACHED dumps (frames where v7 enters miss-state with a
rank-1 near candidate present — the autopsy criterion), so the queue is CPU-cheap and seeded.
By the measured exchange rate (~1,800 clicks decided everything since 46), ~100 clicks gating
an otherwise-ready CPU experiment is the best available spend. Scoring: v1 (comparability) +
the new near-scramble labels (target metric); both reported.

**TIE-BREAK HIERARCHY (appended before any number landed — mixed/partial outcomes are the
MODAL real result, and the table must be total or ambiguity reopens post-hoc argument
exactly where it is most tempting) [AMENDED same-day, still pre-verdict: the original
ordering predated the EXP-BALL-71 instrument audit — Iron-18k (264-event pool, uniform
protocol, non-SPC game) is promoted to the primary detector-metric instrument]:**
1. Pittsford HUMAN rows (viewport capture)
2. primary-family VIEWPORT capture (SPC + Fairport, frozen v1)
3. **IRON-18k ceilings/argmax** (the primary detector-metric instrument)
4. SPC-family detector rows (SPC-18k, then SPC-134/FAIR-6k)
5. reference-label-scored rows (context only)
**Anything inside its event-CI counts as ZERO evidence — not a lean.** A mixed outcome
resolves by walking the hierarchy top-down; the FIRST decisive (outside-CI) row assigns the
pattern; if NO row is decisive, the outcome IS pattern 4 (nothing separates) by definition.

**Strata rule (SPC-full upgraded from paired-only to difficulty-resolved):** paired reads on
SPC-wide instruments report per-stratum columns by set provenance — NORMAL (normal/seg
spans), HARD (clip*/hard/diverge/uncertain), AGREEMENT (*agree* spans). Interpretation is
pre-bound: **geo separating only on AGREEMENT strata = near-zero product value; separation
CONCENTRATED in HARD strata = the shippable signal.** Same cached-dump machinery
(provenance joined from ball_labels set names).

**GPU priority (explicit):** Phase 2 trains + four-span evals OUTRANK the closed-verdict
re-dumps — a verified-closed delay costs nothing; a verdict slip costs the pre-registered
momentum. If the re-dumps slip, **diff5 runs first** (the only verdict that ever showed
frame-level significance is the one most worth re-checking).

**Standing instrument guard (in code, eval_detector):** any eval whose span keeps <50% of
the game's label pool prints an instrument WARNING naming EXP-BALL-71 — the class of bug
that let Iron run a month at 88/576 GT undetected.

**Verdict COMPOSITION (pre-declared — the last free degree of freedom):** the headline is
the tie-break hierarchy WALKED top-down with every row stated decisive-or-zero (paired
EVENT sign test on shared frames, p<0.05); the FULL arm × instrument × strata table ships
with every verdict, no cell omitted as noise. The action table binds the decision; this
binds the telling. Composition is emitted by tooling (`compose_verdict.py` — VALIDATED
2026-07-23 against the settled factorial: reproduces EXP-BALL-63/68 exactly; the validation
caught v1's unpaired CI-exclusion rule wrongly calling diff5 DECISIVE, fixed to the paired
event test before any live verdict).

**Escape hatches closed:**
- **(a)** Pittsford-human PENDING at read time → the verdict is READABLE but the action
  table does NOT fire until row 1 exists or is explicitly waived — otherwise the
  hierarchy's top row was decoration.
- **(b)** New instruments are sanity-checked BEFORE any arm row is read: the champion
  checkpoint scored on each 18k instrument against its truncated history (known-truncation
  caveat stated) — no instrument debugging mid-verdict.

**POWER at the deciding instruments (measured pre-verdict; real event layouts, injected
effects at the pre-registered magnitudes; `power_sim.py`):**

| instrument | effect shape | Δ=0.05 | Δ=0.10 | Δ=0.15 | 80% threshold |
|---|---|---|---|---|---|
| IRON-18k (62 ev) | frame-iid (diffuse) | 0.97 | 1.00 | 1.00 | **Δ≥0.05** |
| IRON-18k | event-block (passages) | 0.59 | 0.65 | 0.84 | **Δ≥0.15** |
| SPC-18k (37 ev) | frame-iid | 1.00 | 1.00 | 1.00 | **Δ≥0.05** |
| SPC-18k | event-block | 0.29 | 0.58 | 0.75 | >0.15 (not reached) |

**Bound verdict language: "pattern 4" prints as "no diffuse effect ≥0.05 and no
passage-concentrated effect ≥0.15 at 80% power (IRON-18k)" — falsifiable, not "nothing
separates."** Structural note: a single flipped passage is undetectable BY CONSTRUCTION
under sign-flip permutation — block effects are detected by how many events flip; Iron's
many short events out-power SPC's few long ones per frame.

**Interpretive fork on pattern 4 (reading note — referee stays FROZEN):** pattern 4 WITH
directional sub-threshold leans CONCENTRATED IN HARD STRATA is the expected signature of a
real passage-shaped effect below the power floor (diff5 — the only characterized effect —
was exactly this shape, and block power needs Δ≥0.15). **That variant routes day-one to
EVAL ENRICHMENT first** (tail queues + the Iron full pool — more events is what raises
block power) before any arc-close. FLAT pattern 4 (no directional strata concentration)
routes to arc-close as written.
- **Concentration BAR (pre-stated before any number):** HARD-strata flip events **≥3:1 in
  the same direction on BOTH wide instruments**, AND the joint binomial null probability of
  the observed asymmetry at the realized event counts **<0.05** (self-checking at any n —
  "some lean somewhere" is otherwise guaranteed by noise). Below the bar = FLAT pattern 4.
- **Enrichment EXIT CONDITION (bounded, not a loop):** enrichment runs until block-effect
  power at Δ=0.10 reaches ≥80% — measured requirement: **~80 Iron-like events**
  (`power_scale.py`: 62→0.69, 80→0.84, 100→0.91). **The Iron FULL pool (264 events, labels
  already exist) overshoots this at ZERO clicks** — the enrichment route is a wider Iron
  span on the re-read dumps (GPU only); the tail queues serve per-game bands and geometry
  spread, not power. Then ONE re-read, and the pattern is FINAL.

**DEPTH-CAL promoted from curiosity to work item:** depth calibration is per-game and fails
SILENTLY cross-game (hn4 NEAR 0.0 on Fairport). Audit result: no settled verdict decided on
a DEPTH-CAL column (they were supplementary rows; EXP-BALL-24 called depth-cal rescoring "a
wash"; 59/63 decided on raw score-argmax) — the hazard is FORWARD-facing: any cross-game
DEPTH-CAL comparison is invalid. **Parked as the first post-verdict roadmap candidate under
EITHER pattern:** a geometry-derived depth prior from the descriptor/optics model
(EXP-BALL-66, r≈0.9) that transfers by construction — data-side, validated mechanism, sits
on this week's infrastructure.

**Stab re-dump action (pre-stated before it lands; outside the Phase 2 table):** if
ctrl_stab-vs-cur confirms pm<0.05 on the wide instruments, `--stabilize` flips to DEFAULT
for future builds and the champion recipe re-runs stabilized — the cheapest available
champion-improvement attempt, data-side like the only lever that ever worked. If it fails,
opt-in stands and the 134-window lean is recorded as noise.

**Instrument admission price (permanent; applies to the tracker port and every future
instrument):** every NEW instrument type gets its own split-half null calibration before
its first live read — miss-events have different length/correlation structure than
flip-events, and the permutation's nominal α holds only under the exchangeability it
assumes. Today's referee is calibrated for THIS instrument class only.

**Referee FINAL (v3, FROZEN @ ac1f42c (now c7c327e) — hash prints in every output):** the Δ-bootstrap
magnitude branch was MEASURED anti-conservative on a 500-split single-arm null
(α@95≈0.10 at 7 events; α@99 still ≈0.07 — stricter percentiles insufficient) → replaced
with an EXACT paired per-event sign-flip PERMUTATION test (α nominal by construction at any
event count). Final validation matrix: all settled factorial pairs zero ✓; ph1v2's
known-real effect reads pm=0.135 at SPC-134 — a quantified POWER FLOOR, not a rule error:
**SPC-134 cannot decide anything but massive effects, which is exactly why IRON-18k/SPC-18k
(62/37 events) are the primary detector instruments.** The un-zeroed trio reverts to
suggestive (diff5 pm=0.093, stab pm=0.090, df3 pm=0.111 — directionally consistent, just
above threshold at 134-window power); NO settled verdict changes. **Embargo queue
re-ordered by consequence: ctrl_stab-vs-cur wide re-dump runs FIRST** (a zero-cost shipping
flag hangs on it, and it would be the month's second data-side win), diff5 second (closure
already protected by mechanism evidence). Rule set frozen until Phase 2 is read; any future
referee change re-reads via the embargo mechanism, never live.

**Referee calibration outcome (2026-07-23 PM, both paths):** sign-test-only was BLIND to the
one known-real effect (ph1v2's long-passage magnitude damage read ev6v7 p=1.00) —
structurally biasing Phase 2 toward pattern 4. The calibrated DUAL rule (paired event sign
test for COUNT asymmetry OR paired Δ-rate bootstrap over shared events for MAGNITUDE) now
catches ph1v2 (d=−0.127[−0.19,−0.03] DECISIVE ✓). **The stronger test also un-zeros three
settled SPC-134 pairs** (diff5-worse d≈−0.13; df3-worse; ctrl_stab-BETTER-than-cur
d≈+0.08 on far-arg). These directions all match the settled leans — but small-event
percentile bootstraps can be anti-conservative, so: **REWRITE EMBARGO — no settled verdict
(63/68) changes until the wide-instrument re-dumps confirm (diff5 first, per GPU priority);
the Phase 2 verdict uses the dual rule from birth** (its instruments were chosen for
exactly this power). If stab-better confirms wide, EXP-BALL-63's opt-in posture is
re-decided on its own entry.

**Tracker-track protocol port (pre-registered BEFORE the Viterbi sweep emits numbers):**
the tracker arc INHERITS this week's protocol rather than relearning it —
(i) viewport-capture noise band = bootstrap over MISS-EVENTS on frozen GT v1 + the
near-scramble set (computed before any arm number is read); (ii) the three miss-cost arms
(nearness×velocity / candidate-margin / combined) are read with the same dual decisive
rule; (iii) `compose_verdict` gets a viewport-capture instrument type — extended, not
hand-read; (iv) tuned on SPC, confirmed on Fairport 06.06, selector-version-coupled (v7).

**Post-verdict DAY ONE (written now, per pattern class):**
- **Patterns 1–2:** adoption work leads (full-recipe retrain of the winning arm, viewport
  gate); re-dumps fill remaining instrument gaps; Mark's clicks go to Pittsford completion.
- **Patterns 3–6:** the detector arc closes; Viterbi/selector track leads; re-dumps run as
  cleanup (diff5 first); Mark's clicks go to the near-scramble batch.

**Fairport-anchor pre-statement (committed BEFORE reading the anchor sweeps, which already
sit unread on disk):**
- Anchors at-or-above SPC level → the self-leak behaves as modeled → proceed unchanged.
- Anchors MATERIALLY BELOW SPC on a trained-on game → Fairport is intrinsically HARDER
  (difficulty confound, not generalization): record it, and Phase 2's Fairport rows map into
  the action table RELATIVE to the anchor (difficulty-normalized), never absolute.

**Metric → viewer:** viewport capture is the fraction of play the virtual camera actually
FRAMES — ~0.77 far / ~0.42 near-scramble is the felt product today. A viewer never sees a
third-decimal ceiling delta; they see the camera miss the play. This is the standing
justification for the arc-close condition and the sanity check on every future funding call:
if a proposed experiment cannot plausibly move viewport capture, it does not run on scarce
resources.

**Detector-arc close condition (also in CURRENT STATE):** if Phase 2 resolves
negative/unseparated (patterns 3–6), the DETECTOR ARC CLOSES. Roadmap becomes: selector
recalibration + Viterbi dynamics; eval enrichment (tail queues, per-game bands);
operator-diversity acquisition; FP16 iGPU work when speed resumes. **The one measured
champion improvement all month was data refresh, not architecture — idle trainers are not a
reason to run detector experiments.**

---

## 2026-07-23 (f): EVAL-GT seeding rule + frozen-backbone person head

**Eval-GT mechanics (Mark):** eval GT is NOT training data — champion-only seeding inherits
the champion's failure modes into the GT that judges it (circular on exactly the
cross-camera question). Rule: **confirm-not-draw for training labels; UNION seeding
(champion + the reference model + competing arms when dumped) with provenance HIDDEN + disagreements as
first-class queue items + an UNSEEDED cold sample (~40–60 frames) measuring seed-miss rate
as a correction term — for all EVAL GT.** Applied to the Pittsford set (champion+the reference model
divergence now; arm-union extension before labeling if timing allows; 60-frame cold audit).

**Person channel:** next attempt = FROZEN-BACKBONE person head on hn4 (sidecar labels, only
the head ± last decoder stage unfrozen). Ball channel byte-identical by construction → no
re-gate, one shipped model, no iGPU cost increase. Joint co-training (λ-sweep) demoted to
fallback — EXP-BALL-70 showed ph1v2's far-ordering damage is the only CI-separated harm in
the audit, so co-training carries measured risk.

**Exchange rate promoted to CURRENT STATE:** ~1,800 clicks decided every verdict since 46;
GPU cycles mostly returned noise over the same span; labels outrank GPU as marginal spend.

---

## 2026-07-23 (e): LABELING BUDGET — Mark's clicks are the scarcest resource in the system (scarcer than GPU)

**Protocol (Mark):**
1. Every labeling ask states (a) the CONSUMER — the experiment/decision the labels unblock
   (no consumer = no ask; aerial stays unlabeled until an aerial experiment exists);
   (b) estimated clicks; (c) why THIS queue beats the alternatives per click right now.
   Never "more labels" generically.
2. **Confirm-not-draw is the default**: queues are pre-seeded with hints where a hint
   source exists (the field-editor pattern — confirm or drag rather than draw from scratch); each queue's
   record states its hint source, and some frames have no hint. Queue-sampling rules are kept privately.
3. **Exchange rate tracked** in `training/docs/LABELING_LOG.md`: labels/session + what each
   batch decided; future asks ranked on that evidence.
4. **Priority order now:** Pittsford Dahua human set FIRST (gates the only human-GT
   cross-camera read of the Phase 2 verdict; seeded, queued before the verdict lands) →
   event-spreading tail queues (30–50 frames × 6–8 tail games — many short passages beat
   dense clips; ~triples eval event count per click and feeds per-game bands) →
   near-scramble viewport labels when selector recalibration is next. Aerial: deferred.

**Also (G1 redefinition, pre-verdict):** G1 primary = CEILING (per-frame basis, ~10× the
event count of argmax flips) + VIEWPORT capture; argmax demoted to directional color.
Rationale in EXP-BALL-70 (the retroactive audit): never gate on a metric whose CI floor
exceeds the effect sizes under study.

**Also (operator axis):** fleet LOO-NN covers THIS operator's rigging habits; the uncovered
axis is OPERATOR diversity. 2–3 games of someone else's footage is the cheapest diversity
acquisition and the real generalization test — a concrete acquisition target, not a
descriptor-space zone. (Check whether the F:/Guest recordings qualify as other-operator.)

---

## 2026-07-23 (c): INTERPOLATION is the headline — every historical number was measured at d=0.37–0.60 from training; generalization has NEVER been measured. Fairport gets NATIVE anchors; pre-registered expectations

**The reframe (Mark):** hn4's 0.965 far-ceiling, ctrl_cur's 0.974, the ±0.078 seed band, and
every G1 threshold were all measured on SPC — whose nearest training games sit at descriptor
distance 0.37–0.60. That is INTERPOLATION. The product deploys onto a fresh rig every game —
GENERALIZATION — and no number in this log has ever measured it.

**Pre-registered (before the Phase 2 verdict lands):**
1. **Fairport 06.06 is EXPECTED to come in below SPC.** When it does, that is the first honest
   generalization-adjacent number, NOT a regression. Do not "fix" it back.
2. **The SPC↔Fairport spread is a tracked metric** from now on (report it with every eval).
3. **Fairport gets NATIVE anchors** — hn4 + ctrl_cur dumped/swept on Fairport 06.06
   (`G:\ballresearch\geodet\anchors_sweep.log`) BEFORE anything gates on it. SPC's G1
   thresholds are never transplanted to another game.
4. Empirical status (EXP-BALL-69): within the interpolation zone the plain detector is
   geometry-insensitive, and the cache contains ZERO generalization-zone points — Phase 2's
   Dahua/holdout evals are the first. Phase 2's novel-geometry rows therefore read as a
   geo-channel-specific test.
5. **ANCHOR CAVEATS (computed 07-23, before the anchors landed):** d(Fairport 06.06 →
   nearest Phase 2 training game) = **0.43** (Western_NY_Flash_away) — Fairport is
   INTERPOLATION-zone for Phase 2, not the hoped-for ~2. *[The "Pittsford-home d=3.32"
   claim later in this point is SUPERSEDED → point 9: its d to the P2 TRAINING set is
   0.75.]* And the historical champions
   (hn4, ctrl_cur) were TRAINED ON 06.06 itself (champion cur list) — their "Fairport-native
   anchors" are SELF-LEAKED: they measure trained-on-game performance, and their SPC→Fairport
   delta is held-out-interpolation vs trained-on, NOT an interpolation→generalization gap.
   The anchors remain useful as difficulty context; the comparison vs Phase 2's clean-held-out
   arms is anchor-FAVORING and must be read as such. **The first genuine generalization-zone
   human-GT points are Pittsford-home 06.25 (d=3.32) + the distant-fleet label queues.**
6. **Pre-registered expected magnitudes** (so results can surprise): for genuine d>2 human-GT
   games — far-ceiling drop **5–12 pts** (0.97 → 0.85–0.92), far-argmax relative drop
   **30–50%**, near-ceiling roughly holds (bigger object). For Fairport 06.06 (interpolation
   + leaked anchors): anchors expected AT-or-ABOVE SPC level; Phase 2 clean arms expected
   modestly below the anchors there.
7. **Dahua verdict rows report REFERENCE-LABEL-scored and HUMAN-scored separately** — labels from a reference model
   carry that model's own errors (0.68-vs-0.05 windy-game error profile), so a reference-label-scored
   "generalization drop" is confounded with label error. The Pittsford human viewport-label
   set is the ONLY human-GT cross-camera point in the design → prioritized.
8. **Attenuation guard:** range restriction ATTENUATES r — "geometry-insensitive within
   d<1.05" must never drift into "geometry doesn't matter"; the null is SILENT about d>2.
9. **[CORRECTION to #5, same-day]** "Pittsford-home d=3.32" was its distance to the nearest
   EVAL game; its distance to the Phase 2 TRAINING set is **0.75** (RNYFC) — adding the Dahua
   training games pulled the training set geometrically around the Dahua eval. **The current
   design therefore has NO generalization-zone (d>2) eval point at all** (SPC ~0.4, Fairport
   0.43, Iron ~0.8, Pittsford 0.75): Phase 2's cross-camera rows measure interpolation-grade
   cross-FAMILY transfer, not generalization. The rescued d>2.4 games (Buffalo-away 2.77,
   RNYFC-home 2.47) are the only genuine generalization candidates in the fleet.
10. **Training-set INTERNAL spread (measured, not assumed):** all-21 pairwise median d=2.69
    (p25 1.90, max 6.44); within-Reolink 1.74, within-Dahua 2.43, cross-family median 3.47
    (min 2.26). **The channel SEES wide spread in training — the mechanism is learnable.**
    Pre-registered accordingly: a weak geo-channel result on the Dahua eval is a
    cross-camera-transfer failure of the CHANNEL (mechanism-specific), NOT a generalization
    null; and a strong one is still not a generalization claim. **Allocation of the two
    rescued d>2.4 games (eval point vs Phase 3 training diversity) is decided AFTER the
    Phase 2 verdict — not defaulted to eval-only.**
11. **The pre-registered magnitudes in #6 are PRIORS, not derived** — no measurement exists
    at d>2 (EXP-BALL-69's null is silent there); they encode object-scale/resolution
    intuition only. Semantics: results OUTSIDE the prior band are surprises requiring
    mechanism analysis; results inside it must NOT be reported as "within expectations"
    as if the priors were evidence. **Comparison denominator pinned: every drop is computed
    vs the SAME checkpoint's SPC number — never vs the leaked Fairport anchors.**
12. **safe_geo seed-2 read order (when it lands):** FIRST as a second estimate of the
    within-arm noise band — ±0.078 came from ONE context (ctrl vs hn4, SPC argmax-far) and
    currently gates every verdict. Confirm → recent "within noise" calls firm up. Diverge →
    re-read the factorial + stab-lean calls against the wider band. Going forward the noise
    band is PER-METRIC-PER-EVAL-GAME (Fairport's 216 GT ≠ SPC's 134). Seesaw-hardening is
    the secondary read.
13. **LOO-NN distribution (fleet, n=67; reference set = fleet-minus-self): median 0.42,
    p90 0.79, max 1.09.** By the fleet's own evidence, a fresh deployment lands
    ~interpolation-distance from a training set that COVERS the fleet — coverage, not
    distance-hardening, is the product lever. Natural-eval tail (LOO-NN>p90): RNYFC-home
    1.09, Buffalo-away 1.09, Chili_Vortex 1.05, 06.01 Pittsford_Mustangs 0.83, Lakefront_home
    0.82, both Irondequoit 0.80–0.82. NB the "2.77/2.47" figures were distances vs the
    21-game P2 TRAINING set; the same games sit at 1.09 vs the fleet. **Every quoted distance
    MUST name its reference set.**
14. **Family-ID confound (pre-registered):** the training spread decomposes into two camera
    families (cross-family median 3.47 dominates). A geo win ONLY on cross-family rows is
    consistent with the channel learning a CAMERA-FAMILY BINARY — Phase 1's degeneration one
    level up. A continuous prior must ALSO show on within-family geometry variation: the
    reinstated 05.30 probe is the designated test. And `--normalize` is itself two-valued
    (per-family target_width 5120/3900) — i.e. norm ENCODES family too — so geo-vs-norm
    alone cannot separate binary from continuous; only the within-family rows can.
15. **Scope reframe (product-critical):** the near-term product path replaces the camera
    family (current Reolink → next hardware tier) — a cross-family transfer at moderate
    geometry distance is EXACTLY the deployment event on the roadmap. **Phase 2 is the dry
    run for that migration**; its result is read as migration evidence, not as a downgraded
    generalization claim.
16. **Event-bootstrap CIs are part of the read protocol:** every reported argmax/ceiling
    carries a 95% CI from resampling flip EVENTS (gap=64, B=2000) on the cached dump —
    eval-sampling noise, per-metric-per-game, zero GPU (`loo_nn_and_bootstrap.py`). Tables
    carry BOTH the seed band and the bootstrap CI (different noise sources). First
    application: SPC is a 7-far/5-near-EVENT instrument and the EXP-BALL-67 seesaw CIs
    overlap (see the 67 addendum).

**Descriptor scope note:** the descriptor covers GEOMETRY (mount/setback/field size via the
polygon), NOT appearance — kits/turf/background familiarity is a separate, secondary leak
axis. Corollary: the reinstated 05.30 Fairport (shared appearance with the 06.06 eval,
d=2.14 different geometry) is Phase 2's cleanest probe isolating the geo channel from visual
familiarity — report it separately in the verdict.

---

## 2026-07-23 (b): Holdouts + leak-judgment by GEOMETRY DISTANCE, not venue names — venue ban REPLACED; small-delta reads are EVENT-level

**Context (Mark):** venue is a bad proxy for geometry BOTH ways — the Fairport-away dates were
re-rigged tournament setups (same venue ≠ same geometry), and a different venue can match eval
geometry closely. Every non-excluded game has a confirmed 10-pt polygon and the optics are
near-deterministic from it (EXP-BALL-66), so judge the polygons, not the names.

**Descriptor + threshold (recorded; `G:\ballresearch\geodet\geom_descriptors.json`):**
per-game `[predicted near-ball px, predicted far-ball px, polygon area fraction, far-line
y fraction]`, z-scored over the 67-game fleet, Euclidean distance. All-pairs distances:
p10=0.96, p25=1.73, median=2.55. **CLOSE = d<p10 (leak-grade), close = d<p25 (flag).**

**Applications (2026-07-23 audit, replaces the same-day venue ban):**
- Fairport 05.28 vs eval 06.06: d=0.45 CLOSE → **stays banned, now with evidence**.
- Fairport 05.30 vs 06.06: d=2.14 DISTANT (re-rigged tripod, the audit confirms it) →
  **REINSTATED into Phase 2 training** (store = 21 games, holdout 5).
- Historical honesty: SPC's nearest training games are Cuyahoga d=0.37, Lakefront_home 0.52,
  Cleveland/Upper90 0.60 → **historical SPC evals measured mostly INTERPOLATION**; Iron's
  nearest is 06.04 Irondequoit d=0.82 (same venue, genuinely close).
- **Phase 2 verdict protocol: STRATIFY, don't ban** — report each eval split by geometry
  distance to the nearest training game; the geo channel's thesis is generalization, so the
  verdict reads from the novel-geometry rows.
- Future holdout choices use geometry distance; venue names are narrative only.

**Also (EXP-BALL-68 correction):** small-delta comparisons REQUIRE the EVENT-level paired
read (same-direction flips clustered within 64 frames; sign test on events). The frame-level
test inflates n — diff5's p=0.004 collapsed to p=0.55 at event level. Encodings remain closed
on direction (nothing ever leaned positive), not on a significance claim.

---

## 2026-07-23: Input ENCODINGS are CLOSED (diff3/diff5/df3 family) — stop funding them

**Context:** the encoding factorial ran across EXP-BALL-51→59→63 with single-seed argmax
deltas inside the documented ±0.078 seed band — unconcludable by construction. Mark's read
protocol: paired per-frame flips on cached dumps first, second seed only if ambiguous.

**Decision (from EXP-BALL-68's paired read):** diff5 is SIGNIFICANTLY worse than control
(p=0.004, 22-vs-6 flips, far-dominated); df3 unresolved leaning worse; the stabilized twin
round is noise. **No encoding variant has ever leaned positive → the diff-encoding family is
closed.** *[MECHANISM ADDENDUM 07-23 PM, from the strata read: diff5's flips concentrate in
HARD strata (6-to-2 events, occlusion/ambiguity frames) — this RULES OUT the noise/jitter
mechanism that motivated the stabilization-interaction hope. The diffs mislead under
occlusion, which stabilization cannot fix. Arc closed at MECHANISM level, not just
direction. Corollary: no encoding variant needs to survive the future RKNN port;
EncodingPrelude remains infrastructure only.]* No further encoding experiments without a NEW mechanism argument that explains why
the diffs would help where these failed. `--stabilize` is unaffected (a robustness feature,
opt-in per EXP-BALL-63, not an encoding). Small-delta SPC conclusions REQUIRE the paired
per-frame read (EXP-BALL-68 protocol) from now on; the 134-GT SPC clip alone cannot resolve
1-3 ball effects — Fairport 06.06 (216 GT, frozen in benchmark v1) is promoted to a CO-EQUAL
held-out eval game, and the three 2026 Fairport-away games are BANNED from training sets
(same venue = eval leak; enforced in the Phase 2 store holdouts). *[Venue ban SUPERSEDED
same-day → entry (b): geometry-distance policy; 05.28 stays banned (d=0.45), 05.30
REINSTATED (d=2.14).]*

---

## 2026-07-22: Field-polygon store hygiene — model-seeded proposals + human confirm in the field editor; ONE repair method; geometry-validated

**Context:** the EXP-BALL-66 optics sweep exposed rot in the polygon store: 4 geometrically
INVERTED 2024 polygons (near/far swapped or stored in raw-vs-rotation-corrected space), 8
non-10-point traces (54-pt dense `gamedata` boundaries, 12/14-pt `sonnet`), house/indoor
recordings registered as games, and NOTHING validating point ordering (`build_field_geometry`
is a catastrophe-gate only — a near/far flip yields a valid homography and silently inverts
`field_depth`).

**Decisions:**
- **Canonical polygon = game.json `field_polygon`, 10 points, near=0-4 (bottom, L→R), far=5-9
  (top, R→L), stored in the DISPLAY space** (frame after `video_rotation` correction).
  `video_rotation` is the camera MOUNT rotation (raw upside-down Dahua = ±180), a separate
  concern from polygon orientation; the 2024 archive's tags were inconsistent and are now fixed
  where they surfaced.
- **Repair method is ONE pipeline** (no per-game hacks): fix `video_rotation` so the frame
  displays upright → re-seed with the field-outline model (`field_outline_v2`, rotation
  auto-resolved by confidence, gate ≥6/10 confident keypoints + fore<1 ordering check) →
  Mark confirms in the field editor (`/static/field-edit.html`, mounted 2026-07-22, deployed).
  Model can't detect the field (blue-turf dome, off-frame touchline) → human draws from the
  default box. Dense legacy traces → reduce to 10-pt (split by y, resample 5+5) as the proposal.
- **Non-games are excluded, not deleted:** `camera__*` raw captures auto-hidden;
  house/indoor recordings get `field_polygon_note: "excluded: …"` (reversible).
- **State (2026-07-22): ALL non-excluded polygons pass the geometry check** (10-pt, near wider
  AND lower, ordered, non-degenerate) — 39 human-confirmed via the editor. A programmatic
  ordering validator goes into `build_field_geometry` with the geometry-conditioned detector
  work so a future flip can never silently invert again.

---

## 2026-07-21: Benchmark GT is FROZEN and VERSIONED — evals pin to a snapshot sha, not live label files

**Context:** ball_labels grow over time (the hourly `selector_label_dedupe` task folds set-labeled
data in), and the viewport-label sets are Mark's product benchmark. Re-scoring the selector/detector
against live files would move the denominators between runs, making "did the change help?"
unanswerable — the same class of drift that the immutable-store decision fixed for training data.

**Decision:** eval GT is snapshotted into `G:\ballresearch\benchmark\vN` (content-addressed, sha over
sorted/normalized rows) and every selector/detector eval CITES the snapshot sha. **benchmark GT
v1 = `3c4d4c5ef44e85cf`** (SPC held-out ball_labels 1785 rows sha 6959a83e; Iron 702 sha 9039aefa;
Fairport 216 sha 4b51f897; viewport sets spc_viewport_worst 700 views sha d1a60bd9, fair_viewport_worst
706 views sha f9992ada). New GT → new vN+1 snapshot, never mutate. The selector-recalibration
before/after is measured on v1.

---

## 2026-07-17: Two-box compute policy — server is the reliable/data-local queue, FORTNITE-OP harvests its own idle windows

**Context:** two GPU boxes with opposite profiles — the server (GTX 1060: slow, always on,
data-local to F:/G:) and FORTNITE-OP (RTX 3060 Ti: ~2.5x faster, sporadically available — it is a
family gaming PC and games preempt everything, incl. one crash under combined load).

**Policy:**
- **Training runs → FORTNITE-OP job queue** (`\server	raining\deploy\queue\{pending,running,done}`,
  FIFO json job specs `{desc, cmd, resume_cmd}`). The `Ph1GameGuard` scheduled task (runs as the
  `training` user, at-startup, auto-restart) polls every 20 s: any GPU-heavy game (worker
  `idle_games` list + Epic/Steam/Riot-path processes >500 MB) → training procs KILLED immediately
  (suspend would pin VRAM and starve the game) and the job returns to `pending` in its resume form;
  5 game-free minutes → oldest pending job dispatched. Interruption cost ≈ epochs since last
  checkpoint; the box turns school hours and overnights into training time unattended.
- **Precision runs (controls, protocol-exact experiments) + all data-touching work (dumps, sweeps,
  store builds, mining) → server**: deterministic timing, no preemption, F:/G: local.
- Cross-box data identity is verifiable via the store index shas (see the versioned-store decision
  above): a FORTNITE-OP job must state the same index sha as its server-side comparators.
- Roblox measured at only 37% GPU / 1.2 GB but STAYS a yield trigger: the criterion is "a kid is
  interactively using the machine", not raw wattage (contention stutters the game; the box already
  crashed once under combined load).

## 2026-07-17: Crop-store indexes are IMMUTABLE and VERSIONED — no in-place mutation, every run records its data (Mark: blocking, before all further experiments)

**Trigger:** EXP-BALL-55 — the hn5 chain mutated `crops_reolink/index.json` in place (−480
GT-guarded negatives, +782 hn5 negatives), so an entire three-lever experiment batch
(EXP-BALL-51/52/53) silently trained on hn5's data while comparing itself against hn4's baseline.
~3 GPU-days of results voided; recovery was only possible because the miner happened to leave an
ad-hoc backup (`index.prehn5.json`).

**Decision (mechanism in `training/data_prep/store_versions.py`):**
- `index_vN.json` snapshots are IMMUTABLE and content-addressed (16-hex sha of the canonical
  JSON); freezing identical content twice returns the same version. Never edited, never deleted.
- `index.json` remains the CURRENT alias (all existing readers keep working), but every mutator
  (`mine_hard_negatives` (tool since removed), `build_human_crops`) pins the store BEFORE and AFTER its write, and
  `build_heatmap_crops` freezes v1 at creation — both sides of any change are recoverable forever.
- Every consumer pins provenance automatically: `HeatmapCropDataset` freezes+records
  `(index_version, index_sha)` on construction; `train_v4_heatmap` prints a `DATA:` line at startup
  and writes `{store, index_version, index_sha}` into every checkpoint; `--index-version N` trains
  on an exact historical snapshot regardless of later mutations.
- Crop `.npy` files are never deleted (de-indexing is the only removal mechanism — which is what
  made the hn4-era restore possible).
- Live stores retro-versioned on the server: `crops_reolink` v1=pre-hn4-mining, v2=hn4-era
  (=`index.prehn5.json`, the control's data), v3=current/hn5-era; `crops_reolink_hn4era` and
  `crops_reolink_dyn` pinned v1. (Shas recorded in the retro-freeze output attached to EXP-BALL-55.)

**Rule going forward:** an experiment that cannot state its store + index version + sha did not
happen. Comparisons across runs must compare index shas first.

## 2026-07-12: Indoor/dome venues (blue turf) ARE in scope for the ball detector

Mark confirmed indoor games are in scope, so the grass-trained detector cannot simply exclude
blue-turf/dome surfaces — it must learn them. Cuyahoga 03.21 (indoor dome, deep-blue turf, flat
artificial light, extreme fisheye) is the out-of-distribution surface case behind the lowest reference-model
confidence of any game (median 0.298); see EXP-BALL-45. Implication: indoor/turf games need ball
labels + inclusion in DETECTOR training (not just the green-grass corpus) — a domain-diversity gap
tracked on the detector B-track, orthogonal to the selector.

## 2026-07-10: ONE homegrown path — detect/select/plan/render as swappable product steps; internal render camera brain DELETED

**The decision (Mark, verbatim intent).** "I want ONE PATH THROUGH OUR HOMEGROWN CODE ... modular and
configurable through config file updates ... the single homegrown detect/select/plan/render path",
where "any pipeline step should be able to be replaced independently" (detector, selector, planner,
renderer). Implemented as four registered pipeline steps with artifact contracts between them:

| step | in -> out | swap unit |
|---|---|---|
| `ball_detect` | video + field polygon -> `candidates/1` (raw top-K heatmap peaks/frame) | detector (ONNX heatmap net) |
| `ball_select` | `candidates/1` + polygon -> `trajectory.json` (dense [x,y]/null per frame) | selection stack (selector .npz + physics Viterbi + RTS) |
| `plan_camera` | trajectory + polygon -> `camera_path/1` ({center, hfov}/frame) | cinematography |
| `render` | video + `camera_path/1` -> broadcast mp4 | projection/encode |

**What moved/died.**
- The champion selection stack moved INTO the product (`video_grouper/inference/`:
  `world_geometry`, `iso_warp`, `ball_detector`, `ball_selector`, `ball_tracker`); the training
  modules are now re-export shims, so the harness exercises the exact shipped implementation.
- The renderer's internal camera brain (`_tick`: pan smoother, zone/speed zoom, dead-ball logic,
  off-field rejection — the render branch's follow-the-track controller) is DELETED, along with the
  old YOLO-tile detector and the plain Kalman `track` step. The `render` step consumes the camera
  path as a REQUIRED artifact — a missing artifact is a hard error, never a silent fallback (this
  forks `feat/broadcast-camera-render`'s render.py; accepted knowingly).
- Product runtime stays torch-free: HeatmapNet exports to ONNX (sigmoid baked in), the selector to
  numpy `.npz` — both export CLIs parity-check torch vs product inference before writing.

**Why.** Two camera brains (planner + `_tick` fallback) and two tracker generations in the shipped
code meant reviewable output could silently come from a path we don't ship. Post-parity-proof
(2026-07-10, px-max=0), the dumb-renderer chain IS the product; everything else is drift risk.

## 2026-07-02: Decode raw per-segment clips, not the combined video, for crop/strip extraction

**Context.** The per-game `combined.mp4` is a stream-copy concat of the raw camera segments with
realigned audio — it's VFR, slow to decode end-to-end, and one corrupt packet crashes the whole decode
(the Flaitz game produced no far-label set). Verified the combined's frame `offset+f` is bit-identical
to raw-segment frame `f` (0.00 diff, incl. cross-segment).
**Decision.** Extract wanted frames from the **raw per-segment clips** via `data_prep/segment_decode`
(`global = segment.global_offset + f`; GOP=20 / VFR-aware keyframe-seek + presentation-order PTS
matching). Frame-exact, corruption-isolated per segment, and fast (decode ~one GOP per label). Applies
to `build_far_label_queue` (tool since removed) and `build_human_crops`; replaces the earlier stop-at-corruption stopgap.
**Trade-off.** Building the per-segment PTS map demuxes the whole clip (I/O), so the win is avoiding
the full *decode*, not the full read — still ~an order of magnitude less decode work than sequential.

## 2026-06-30: Ball detector trained on labels from a reference model; train a detector, not a viewport model

**The decision.** We train OUR ball **detector** (HeatmapNet) and run it through OUR **existing** tracker
(`world_model.reranker.track_ball`) to produce the viewport. We do **not** train a viewport/end-to-end model.
The detector's training labels were labels from a reference model, with human ball labels overriding them.
Measured basis: EXP-BALL-16.

---

## 2026-06-26: `orientation` is RAW-camera provenance, NOT a flip instruction — derive flip from the resolved video's rotation tag

**The trap:** the registry/`game.json` `orientation` field (12 `upside_down`, 91 right-side-up) describes how the
**raw camera was mounted** — it does NOT mean "the video you'll decode is upside-down." Two different corrections exist
in the corpus, both yielding right-side-up frames when read correctly:
- **Tag method (7-10 of the upside_down games):** upside-down pixels + a **`rotation=-180` displaymatrix tag**, as a
  stream-COPY `<slug>-raw.mp4` (no re-encode). **cv2 auto-applies** the tag → right-side-up. **PyAV/libav IGNORE
  display-rotation by default** → upside-down unless the reader applies it.
- **Baked method (e.g. `flash__2025.05.17_vs_NY_Rush_away`, `heat__2025.06.02_vs_Fairport_home`):** the flip is baked
  into the **pixels**, NO tag. Every reader gets right-side-up. **These were vision-confirmed right-side-up — flipping
  them (adding a -180 tag) would INVERT them.** (Their `needs_flip=True` registry flag was stale-for-processing.)

**RULE (so no session naively flips on the `orientation` field):**
1. **Never flip based on `orientation` alone.** Derive the action from the **resolved video's actual rotation tag**.
2. `game.json.video_rotation` = the resolved (`resolve_source`) video's display-rotation (`-180` for tag-corrected
   games, `0` otherwise incl. baked + natively-upright). **cv2 consumers: do nothing** (auto-applied). **PyAV / any
   non-cv2 reader: apply `video_rotation`** (rotate 180° if `-180`), or its frames will be upside-down vs the
   right-side-up labels/polygon.
3. `needs_flip` is DROPPED (was `upside_down ∧ no corrected_video`, stale-prone, and described the raw not the
   processed video). `orientation` stays as provenance only.

**Load-bearing follow-up:** the crop/dewarp builder (PyAV) MUST honor `video_rotation` — otherwise its crops for the
~10 tag-corrected games come out upside-down vs their right-side-up labels (silent train-data corruption). Verify before
the next training run. See [[feedback_verify_label_semantics_with_vision]].

## 2026-06-26: Human far-labels were made on DIFFERENT source videos than the detections — align by frame-matched offset

**The trap (so no future session re-derives it):** the 27 `D:\training_data\far_label\<set>\` sets were NOT all
labeled on the same video the marathon/detections use. Their `manifest.json` `clip` field points at whatever the
annotator opened, which is one of FOUR source kinds — each needs different handling to land on the canonical `(seg,f)`:

| clip kind | example | how `frame_idx` maps to `(seg,f)` |
|---|---|---|
| **per-segment** | a single `RecM09_*.mp4` in the F: game dir | `seg` = clip stem, `f` = `frame_idx` (no offset) |
| **full combined** | `D:\soccer-cam-storage\<date>\combined.mp4` (== F: `combined.mp4`, same frame count) | `frame_idx` → offset table directly (offset 0). e.g. Pittsford `__queue` |
| **start-TRIMMED raw** | `D:\soccer-cam-storage\<date>\...raw.mp4` (FEWER frames than F: combined) | `frame_idx + OFFSET` → offset table. **constant per-game start-trim** |
| **derived test-clip** | `D:\detect_work\v4_test_clips\*.mp4` (small contiguous extract) | frame-match the extract into the combined → source start; `frame_idx + start` |

**Canonical frame basis = the registry-resolved `F:\...\<game>\combined.mp4`** (== concat of the RecM09 segments;
`game.json` `segments[].global_offset` is built from it). The marathon (`resolve_source` → `kind=combined`) and all
detections use it. **A label clip's frame numbering must be aligned to THIS before trusting `(seg,f)`.**

**Alignment method (proven, automated in `build_ball_labels.py:raw_to_combined_offset`):** frame-match the label clip
against the combined — downscaled (160×90) grayscale mean-abs-diff, swept over candidate offsets; a true match reads
**diff ≈ 0.0 (pixel-identical)** and the offset is **constant across the whole game (no drift)** → a single integer
recovers every label. **Vision-verify** at least one recovered label lands on the ball (HARD GATE — this caught the
original mis-map: markers on grass via the wrong basis vs on the ball via the right one). See
[[feedback_verify_label_semantics_with_vision]].

**Per-game offsets computed (raw `frame_idx` → combined frame):**
| game | label source | offset | source frames | combined frames |
|---|---|---|---|---|
| `heat__2026.05.31_vs_Spencerport_gold_2_away` | `...spencerport-gold-2...-raw.mp4` (trimmed) | **+1162** | 80,640 | 81,800 |
| `heat__2026.06.15_vs_Irondequoit_away` (`heat_0615_*` sets) | trimmed raw | **+1181** | — | 109,340 |
| `heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28` (`__queue`) | full `combined.mp4` | **~0** | 113,460 | 113,460 |
| `irondequoit` test-clip set | `v4_test_clips\irondequoit_far_*.mp4` (762-frame extract) | frame-matched start (pending) | 762 | 109,340 |

These offsets are also written into each game's `ball_labels.jsonl` `_meta` header (per-set provenance: `source_clip`,
`basis`, `offset`) so the data is self-describing. Recompute via the frame-match if a video is ever re-encoded.

## 2026-06-26: Frame indexing = canonical (seg,f) + derived global_offset; corruption handled via corrupt[] ranges + one decode policy

**Context:** Producers currently disagree on frame keys — some key by a running **global**
frame; `gamedata` `labels.jsonl`/`track.jsonl` key by **(seg, f)** per-segment; `viewport.json`
is global. Mark: store an overall frame offset so it's consistent, and handle the corrupt-frame case (the
`heat__2026.06.08_vs_Hilton_Heat_Flaitz_away` reolink game that crash-looped the curve's crop builder).

**Minimal investigation (06.08, the one confirmed-corrupt game):** 25 raw reolink segments + a 18.9 GB `combined.mp4`.
Demux packet count == header frame count **exactly on all 25 segments AND the combined (143,800), with zero demux
errors**. So: no truncation, no missing packets, and `combined = Σ segments` holds precisely. **The corruption does
NOT drop frames from the stream** — it is decode-level (a concealable bad frame) or, more likely per the prior note,
an OOM in the crop builder (pixel accumulation on the 16 GB box), i.e. NOT data loss. (Stopped the full triple-decode
classification as non-essential — it does not change the schema.)

**Decision:**
1. **Canonical key = `(seg, f)`** — `seg` = segment filename stem, `f` = 0-based decode index within that segment.
   Per-segment indexing isolates corruption (a bad frame in segment k cannot shift indices in k+1..N) and works with
   or without a physical `combined.mp4`. Matches the existing `gamedata` schema.
2. **Global frame is DERIVED, not stored per record:** `game.json` `segments[]` carries `frames` (actual decoded
   count) + `global_offset` (cumulative prior decoded frames, in registry segment order). `global_frame =
   global_offset[seg] + f`. Recomputable from one corrected count without rewriting any measurement record. (06.08
   shows header==packets==offset, so offsets are trustworthy; build them from the canonical decode, never header alone.)
3. **Corruption handling = `corrupt` ranges per segment** in `game.json` (`"corrupt":[[f_start,f_end],...]`, empty
   when clean), populated by the canonical decode pass (ffmpeg `-v error` / PyAV error-scan). Consumers skip those
   frame ranges for labels/training. No PTS/`t` field needed **because frame count is preserved through concealment**
   — if a future game ever shows decoders disagreeing on COUNT (mid-stream frame *drops*, not just bad pixels), revisit
   by adding a `t` (PTS seconds) anchor.
4. **One canonical, error-tolerant, count-preserving decode policy** for ALL producers (marathon/cv2, crop-builder/PyAV,
   viewport indexer) so `(seg, f)` denotes the same frame everywhere even through a corrupt spot. The 06.08 curve crash
   was a crop-builder OOM, fixed by streaming/memory limits — separate from indexing.

**Data-shape primitives (locked):** point `[x,y]` · detection `[x,y,conf]` · **viewport `[cx,cy,w,h]`** (center+size:
pan=cx,cy, zoom=w,h — matches how the broadcast crop is parameterized) · polygon `[[x,y],…]`. All source px in the
segment's native resolution (declared in `game.json`). Per-frame record envelope: `{"seg","f", …}` (+ `p`/`d`/`v`).

## 2026-06-26: Per-game measurement store = JSONL sidecars next to the video on F: (retire manifest.db)

**Context (Mark):** "I only want to maintain the jsonl file, not the manifest db — the sqlite DBs were
fragile, and were only necessary when we were using the tiling approach." + "The F drive archive is the most
important — the sidecars 100% need to end up there." + "write these sidecar files next to the video files, not
in some other random directory where they will get lost." We had accumulated 4+ parallel stores for the same
measurements (the reference-model detections dump+`viewport.json` whole-file JSON; `F:\gamedata\<gid>\`
keyed-dir `labels.jsonl`/`track.jsonl`; `D:\training_data\far_label\…\labels.json` human labels on the
**transient** D: tier; `manifest.db` ball tables) — fragmented, some off the F: archive, easy to orphan.

**Verified facts:** all 103 registry games have their `path` (video dir) **on F:** and present on disk
(`F:\Flash_2013s\<game>\`, `F:\Heat_2012s\<game>\`). The app already writes its camera-framing sidecar next to the video as
`<processed>.mp4.jsonl`. The existing `gamedata` store already uses a clean per-segment jsonl schema
`{"seg","f","x","y","qa"}` (`labels.jsonl`) / `{"seg","f","x","y"}` (`track.jsonl`) read by `gamedata.py` (`gd`).

**Decision:** ONE canonical store — **append-only JSONL sidecars written into each game's own video dir on F:**
(`<registry path>`), beside the segment `.mp4`s. **No SQLite/manifest.db going forward** (legacy DBs become
derived/droppable; they existed only for the retired tiling pipeline). Per-game files:

| file | content | schema (one record per line) |
|---|---|---|
| `game.json` | meta (NOT jsonl) | game_id, team, camera, segments[], w/h/fps, field polygon, play_windows, schema_version |
| `ball_labels.jsonl` | human GT + visibility (**precious**) | `{"seg","f","a","p":[x,y],"src","set","ts"}` (`p` only when a=ball)  a∈ball\|not_visible\|out_of_play |
| `ball_track.jsonl` | canonical selected ball path | `{"seg","f","x","y"}` |
| reference-detection sidecar | reference-model raw ball detections (research input; layout not documented here) | — |
| converted camera-framing file | research conversion of the app's camera center (not the app-native `.mp4.jsonl` `{t,xy}`) | `{"seg","f","x","y"}` |
| `homegrown_detections.jsonl` | (future) our detector | `{"seg","f","x","y","conf","model"}` |
| `homegrown_viewport.jsonl` | (future) our camera center | `{"seg","f","x","y","model"}` |

Naming pattern for our own files: `homegrown_<measurement>.jsonl` (measurement ∈ detections\|viewport); the
reference-model and converted framing files above keep their historical names (listed here by role)
+ producer-neutral ground-truth (`ball_labels`=human, `ball_track`=canonical). Adding a producer/measurement later
= a new file, zero migration. Keep the existing `{seg,f,x,y}` **per-segment** frame indexing (matches the
multi-segment reality; no fragile global-frame mapping). Coords = that segment's native source px (declared in
`game.json`). Each `.jsonl` opens with a `{"_meta":{schema_version,units,frame_base}}` header line so it is
self-describing standalone.

**Why:** consistent (same files/schema every game) · resilient/safe (append-only — a crash loses ≤1 line, no
SQLite corruption, no whole-file rewrites like `detections.json`) · easy-read (one JSON/line, grep/tail) ·
easy-parse (`for line in f: json.loads`, or `gd`) · future-proof. Co-located with the video so a measurement can
never be orphaned from its source; 100% on the F: permanent archive.

**Migration (incremental, additive-first):** (1) convert the 61 `viewport.json` → the converted camera-framing file; (2) consolidate the 27 `D:\far_label` sets →
per-game `ball_labels.jsonl` (carry `src`/`set`/`ts` provenance — gets the precious human labels off transient D:);
(3) migrate `F:\gamedata\` `labels`/`track` jsonl next to the video and **repoint `gamedata.py` + DATA_INVENTORY.md**;
(4) stop writing measurements to manifest.db. Do additive writes first; defer deletions/repointing until verified.

**Trade-off / open:** layout is **flat files in the video dir** (matches the existing per-video `.mp4.jsonl` sidecar precedent) rather
than a `measurements\` subdir. Retiring manifest.db is a go-forward stance for the *measurement streams*; a full
sweep of all manifest.db readers/writers (field_boundary, game_phases) is a separate follow-up, not this change.

## 2026-06-26: Split preprocessing — our dewarp for training, meters for eval

**Decision (Mark, 2026-06-26):** detector training and evaluation each use the preprocessing that suits
them instead of one shared resize. Detector training runs on our own
perspective-normalized / dewarped crops with **isotropic** per-camera ball-scale normalization. Evaluation
is scored **in meters on the field plane** (`geom.image_to_world`), which gives both sides a common scoring
unit (it does not undo preprocessing effects on what each detector finds; see EXP-BALL-15).

**Guardrails:**
- **Isotropic everywhere is a hard rule** — any aspect-distorting resize is banned in all of this repository's
  preprocessing stages. An aspect-distorting resize that squished Dahua frames vertically put ~16% of
  confident top-1 detections on the WRONG object (EXP-BALL-15). Per-camera normalization must scale, never squish.
- Shipped-model export stays **fixed-shape fp32** (ORT graph-fusion / DML-iGPU efficiency; Pascal fp16 is crippled).

## 2026-06-25: Halt the data-scaling curve at 4 rows; pivot to the recall experiment; defer N=16

**Context:** The data-scaling curve completed N=1/2/4/8 (4 rows) and those already answer its question —
more games on the current recipe does not improve recall (HARD R15 bounces 0.39/0.22/0.36/0.33; NORMAL R15
flat-to-regressed 0.155/0.081/0.153/0.009). The final N=16 row then entered a crash-loop: the orchestrator
relaunched `iter_run` ~25× over 2h, each failing rc=1 with **no Python traceback**, dying deterministically while
building crops for one game (`guzzetta__2026.06.08_vs_Hilton_Heat_Flaitz`). No-traceback + native = a PyAV decode
segfault (`0xC0000005`, the known issue on this box) or a 16 GB-RAM OOM on that video — environmental, not a code
bug. G: had 20 GB free, so not disk.

**Decision (Mark, 2026-06-25):**
- **Accept the 4-row curve as the scaling answer and halt the orchestrator** (done; `curve.jsonl` preserved).
- **Pivot the GPU to the staged recall experiment (EXP-BALL-13) immediately.** A 5th point on an already-flat line,
  gated behind debugging one game's native decode crash, is near-zero value; the recall recipe-change is the lever.
- **Debug the 06.08 video in a parallel CPU sub-agent** (decode triage / re-encode), and **run N=16 AFTER the
  recall experiment finishes**, with the fixed video — not before. The recall run does not include 06.08, so it is
  unaffected by the crash.

**Why:** This is the second time the curve-vs-recall GPU question arose; the first answer ("finish curve first")
was premised on the curve being able to finish cheaply, which the native crash falsified. The curve's purpose
(measure whether data scaling fixes recall) is fulfilled by the 4 rows; chasing the 5th costs hours for no new
signal. Deferring rather than abandoning N=16 keeps the curve completable once the video is fixed.

**Trade-off:** The curve headline is 4 points not 5 until N=16 reruns; acceptable since the trend is unambiguous
and N=16 is queued, not dropped. crops_game (the curve's 14 built games) is **retained** specifically so the
deferred N=16 reuses it rather than rebuilding 2h of crops.

## 2026-06-24: Stop selection engineering — the far-ball gap is detector-recall-bound, not tracker-bound

**Context:** A focused 5-experiment chain (EXP-BALL-08..12, all CPU-only, curve undisturbed) re-scored the
detector + `track_ball` against the app's framing on clean human GT and decomposed the loss. Findings: the
"~5× worse than the app's framing" headline was measured on a far-third-only GT sample with a circular
baseline; on clean human GT (`spc_normal1`, EXP-BALL-09) the gap is still large (our tracker 0.153 vs the app
viewport 0.748), but the GT was entirely the far sliver, so it says nothing about mid/near play. On clean GT the honest app-viewport score is 0.748, and
the reference model's raw detector's per-band selection success on Irondequoit 06.15 is 0.27 far / 0.57 mid / 0.71 near
(EXP-BALL-10) — selection gets harder with distance; our detector's mid/near selection on that game was not measured.
The far third is where the gap was measured. Far is *not* a tracker problem: our shipped meters-Viterbi/
Kalman adds nothing on far (0.153→0.153) and its teleport gate hard-forbids the correct far candidate 82.5%
of the time (far m/px is 0.09–0.19, so a correct far move looks like a 67 m teleport). A simple
smoothing baseline **doubles** our far recall (0.153→0.342 on our detector; an optional variant of it reached 0.369 on the same input): an oracle
*perfect* per-frame selector = 0.811 un-smoothed but collapses to 0.369 through the same baseline (the
baseline is a ~16–19 m floor), and our detector's far argmax is only 13.5% ball-centered.

**Decision:**
- **No more selection/tracker engineering as the path to the far gap.** It is characterized and near its
  ceiling. The dominant remaining wall is **detector far-RECALL** — getting the ball to be the argmax — which
  the venue-diversity data-scaling curve and the new far-label sets directly target. That is the primary lever.
- **Bank, but do not yet ship, the far-band simplification:** replace the far-band selector with the simple
  smoothing baseline (or minimally drop the teleport gate behind a far-band flag) for a cheap ~2.2× far win. It is
  **gated on a near/mid no-regression A/B**, which needs a continuous near/mid candidate stream (GPU/decode →
  post-curve). The shipped `reranker.py` default stays untouched until that check passes. Geometric evidence
  (the fix scales the budget by local m/px, which collapses 4–15× from far to near with a `max(scale,1)`
  guard) says it cannot loosen near/mid association — but we verify empirically before shipping.
- **Open a post-curve detector experiment:** test whether a different operating input resolution for our
  detector raises its far argmax.

**Why:** The decomposition is unambiguous — every downstream selector/smoother is capped by how often the ball
is the per-frame argmax, and ours is 13.5% on far. Spending more on selection chases a ~0.06–0.19 residual
while the detector caps the whole system. This also corrects the prior session's framing that "the tracker
beats the reference model" (that 0.58 was 5 cherry-picked clips; on continuous far play the same tracker is 0.153).

**Trade-off:** We leave a real ~2.2× far-selection win on the bench until the near/mid regression check is
possible. Acceptable: shipping an unverified change to the live broadcast selector risks regressing the 70%
of play (near/mid) that already works, and the detector lever dwarfs it anyway.

## 2026-06-24: 6/15 active-play windows go in the canonical `play_windows.json` at TRUE fps, keyed by archive id

**Context:** Mark gave exact active-play windows for `heat__2026.06.15_vs_Irondequoit_away`. Two ambiguities
had to be resolved when persisting them: (a) **which store/key**, and (b) **which fps** to convert
seconds→frames with.

**Decision:**
- **Store = the existing `G:\ballresearch\play_windows.json`** — the canonical active-play store for 2026
  games (which have no per-game `manifest.db`; 2024/25 games carry their phases in `manifest.db`
  `game_phases`). It is read by the standard accessor `gamedata_sources.play_windows()` and directly by the
  research training scripts. No new side-file was
  created — that would have violated the "one canonical store, never invent side-files" rule.
- **Key = `guzzetta__2026.06.15_vs_Irondequoit`** (the private archive's directory name), NOT the registry id
  `heat__…`. Every existing entry is keyed by that directory name, and the research scripts do an
  **exact-key** lookup on that name. Heat archives carry the legacy `guzzetta__` prefix. The registry-id
  fallback in `gamedata_sources.play_windows()` (token-overlap ≥4) still resolves `heat__…away` to this entry
  unambiguously (overlap 5; the 6/04 sibling is overlap 3 and has `windows:null`).
- **fps = the video's TRUE 19.815** (measured `average_rate=19.8149`, 108160 frames / 5458.5 s), NOT the
  integer `FPS=20` proxy `add_play_windows.py` uses for the other 2026 entries. At 91 minutes the proxy drifts
  ~1% (~50 frames by game-end) — fine as a coarse warmup/halftime cut, but Mark supplied precise frames so we
  store them precisely. These raw-frame indices equal the archive global-frame space (concat of the 19
  segments), so they need no conversion for the `iter_run.py` `base+f` consumer.

**Why:** Match the existing mechanism exactly (so the running filter picks it up with zero new code), keep a
single source of truth, and prefer the precise frames Mark measured over a 20-fps approximation now that we
have them. The `FPS=20` proxy entries are left untouched (reversing them is a separate cleanup, not in scope).

**Trade-off:** Mild inconsistency — 6/15 uses true fps while sibling 2026 entries use the 20-fps proxy. Worth
it: the proxy is an acknowledged approximation, and active-play gating is robust to the ~1% it would cost.

## 2026-06-24: Invalid data-scaling curve is quarantined + regenerated, not trusted

**Context:** The data-scaling curve (`<research-dir>\curve.jsonl`, N=1..16) was produced
by a stale `iter_run.py` that silently trained on only ~4 games at every N (12/16 games hit a now-deleted
`"NO polygon … skip"` path). The metric was flat — but because of the bug, not because venue diversity
fails to help. A previous session believed the polygon fix had de-risked the curve; the fix was real but
landed *after* the curve ran.

**Decision:** Treat the curve row as untrustworthy on its own. Concretely:
- **Quarantine, never delete:** the bad curve is preserved as `curve.jsonl.buggy4games_<ts>` (history),
  and the curve regenerated from N=1 with the fixed binary.
- **Verify game-count from the run log, not the curve row:** every `iter_N{N}.log` prints
  `train roots (K games)` — `K` must equal the resolved game count, else the point is invalid. The curve
  row's `games` list is the *requested* set, not what trained.
- **One orchestrator owns the curve** (single GPU job; it writes a `curve_gpu.flag` so the variant filler
  yields). Re-running with the fixed code is cheap relative to trusting a silently-broken result.

**Why:** This is the second time a silent data-selection bug (first the fuzzy resolver, now a stale
binary) gutted the curve. The lesson (per "verify before reporting", "verify tracks before videos"):
a green-looking metric file is not evidence the intended data trained — confirm the denominator.

## 2026-06-24: NORMAL-play eval requires a clean on-field + in-band ground truth

**Context:** The curve's NORMAL split scored the detector against confident reference-model detections near the app viewport
— with **no on-field test**.
45% of that "normal" GT lands off-field or outside the eroded eval band-mask (far-sideline corner),
where the detector structurally cannot fire. That caps the NORMAL ceiling well below 1.0 regardless of
model quality, making the "normal-play collapse" partly an eval artifact.

**Decision:** The honest NORMAL metric filters GT to **on-field (inside the raw field polygon, ≤40 px
margin) AND inside the eroded eval band-mask** — i.e. only frames the detector can win. HARD (human far
labels) stays as-is (already 92% in-mask). A standalone `clean_eval.py` (CPU-only, reuses the
`spc_eval_cache` buffers; lives in `G:\ballresearch` scratch, not the repo) reports raw_normal vs
clean_normal side by side so the artifact magnitude stays visible. reference-as-GT in NORMAL remains a
known circularity to audit (human-sample a few normal frames) before any "matches the reference model" claim.

**Why:** Comparing the reference model (0.96 normal R15) to a detector scored on targets it's masked out of is not a
fair head-to-head. Measure each side only where the task is winnable, and keep the off-field/masked count
in the report.

## 2026-06-24: NORMAL GT is HUMAN labels, not a filtered reference-model proxy (supersedes the filter-only fix)

**Context:** The prior entry (same day) proposed making NORMAL honest by *filtering* the reference-derived
GT to on-field + in-band. Investigating further (EXP-BALL-03): filtering still inherits the reference model's
**circularity** — the proxy only contains balls the reference model already detected confidently, so it can't include
the balls the reference model misses, which is precisely where the detector is supposed to win. A filtered
proxy raises the ceiling but still can't measure the detector's real edge. Separately, I confirmed (vision
+ y-distribution) that the existing Spencerport human labels (`spc_clip1..5`) are **far-ball** GT — they
correctly feed HARD and are NOT usable as normal-play GT. So no existing human normal-play GT existed.

**Decision:** The honest NORMAL split uses **human normal-play labels**, collected with the same far-label
tool that produced `spc_clip*`. Concretely:
- New set **`spc_normal1`** = Spencerport frames 9460–10020 (141 frames, every-4th) — a continuous
  active-play stretch, expected to be near/mid-field (EXP-BALL-08 found its labels far-third only), inside the eval window [7900,11500], in the gap between spc_clip3 and
  spc_clip4. Built by the canonical `G:\ballresearch\farlabel_clip.py`; served by the running annotation
  server from `D:\training_data\far_label\spc_normal1\`.
- **Naming convention:** `spc_normal*` = human NORMAL-play GT; `spc_clip*` / `spc_diverge` /
  `spc_hard_review` = human FAR GT (HARD). The eval split routes by this prefix.
- **Wiring (server scratch `iter_run.py` + `reeval_clean.py`):** HARD ingestion excludes `spc_normal*`;
  NORMAL prefers human `spc_normal*` labels and falls back to the (filtered) reference-model proxy ONLY while no
  `spc_normal*` labels exist — so the in-flight curve is not disturbed and self-corrects once labeled.
- The filter-only approach from the prior entry is retained solely as the labeled-yet fallback, not the
  target metric.

**Why:** A detector whose whole value proposition is "finds balls the reference model loses" cannot be honestly graded
against "balls the reference model found." Human GT is the only non-circular NORMAL reference. The cost is one ~141-
click human pass; the payoff is the first interpretable NORMAL number for the venue-diversity question.

## 2026-06-15: v4 (perspective-normalized, warped) added ALONGSIDE v3 (tile) — additive, not a rename

**Context:** The perspective-normalized full-frame detector was drafted on this branch under the
name "v3", but "v3" was already the tile-based detector lineage (`train_v3.py`, `train.py`'s
`V3_*` config + their tests). Conflating them was confusing.

**Decisions:**
- **The new perspective-normalized, warped-full-frame strategy is designated v4.** The existing
  tile-based detector keeps the v3 name. They are two coexisting strategies.
- **Additive, not a rename.** The v3 path is **fully maintained** and left untouched —
  `train_v3.py`, `training/train.py` (incl. its `V3_*` hyperparameters), the shared `manifest.py`
  dataset knobs, and their tests are unchanged. v4 is added as **new files only**:
  `training/train_v4.py` (warped entry scaffold), `training/data_prep/warped_pack.py`
  (pre-decoded warped-frame shards), `training/experiments/io_benchmark.py` (the I/O gate),
  `tests/test_warped_pack.py`. The perspective **design docs** (PERSPECTIVE_NORMALIZED_DETECTOR.md)
  are relabeled v4 because they describe the v4 strategy — that is correct labeling, not removal of
  any v3 content.
- **train_v4 fixes the v3 starvation:** persistent-worker DataLoader (`workers` default 8, not 0)
  + no train-time JPEG decode (warp once, offline, into shards).

**Trade-off:** Two training entry points (tile v3 + warped v4) and some shared dataset knobs. Worth
it: v3 stays a working fallback while v4 is validated, and the lineage is unambiguous.

---

## 2026-06-15: Reolink capture image profile tuned for on-field color differentiation

**Context:** Far balls wash out against bright sky/sun-flared grass. The fix is capture-side
(can't repair recorded footage). Tuned the "SoccerCam" Duo 3 PoE against a controlled paused scene
and measured each setting objectively on the field region (Lab chroma spread = color separability,
luminance contrast, and saturation/highlight clipping %).

**Findings (measured, not eyeballed):**
- **Color differentiation is near its ceiling at moderate saturation.** `chroma_spread` is ~flat
  (~14) across all settings — more saturation raises vividness (chroma_mean 47→63) but NOT
  separability, and **clips**: saturation 175 → 23% of field pixels saturation-clipped, 185 → 37%.
  Clipping *merges* colors, so over-saturation actively hurts. ⇒ **cap saturation at 150.**
- **WDR (`backLight=DynamicRangeControl`) on** keeps highlight detail in the high-dynamic-range
  sun+field scene; `drc` 150 (110–200 barely moved the metric).
- **`nr3d` (3D noise reduction) is the big un-baked lever:** OFF recovers ~16× more fine detail
  (Laplacian variance 8→160), i.e. it currently smooths away the texture a 3–8px far ball lives in.
  NOT flipped by default — it trades detail for noise that eats the 20 Mbps bitrate. **Open
  experiment:** A/B nr3d on/off (likely with a bitrate bump) on real far-ball footage before
  committing.
- Window/highlight clipping itself is lens/sensor physics and is NOT a goal (per Mark).

**Decision:** Baked the proven profile into `ReolinkCamera.apply_optimal_settings`
(`OUTDOOR_ISP`/`OUTDOOR_IMAGE` in `video_grouper/cameras/reolink.py`): WDR on, drc 150,
dayNight=Color (locked, no daytime IR flip), antiFlicker Off, saturation 150, contrast 140,
bright 118, sharpen 145. `get_current_settings` now reports WDR/sat/contrast/nr3d.

**Caveat:** Tuned on an emissive TV scene; saturation/contrast/WDR are scene-independent processing
curves so this is a sound baseline, but validate on the next real game. `gain` is locked 40–40 and
not settable via the HTTP API on this model, limiting direct exposure control.

---

## 2026-06-15: v4 detector pivots from bbox regression to a heatmap + multi-frame design

**Context:** The first real eval killed the bbox approach. A nano bbox detector trained on the
reference-detector bootstrap at TW=3264, evaluated center-distance vs Mark's human far-ball ground
truth (162 balls): **far-recall 12% @ conf0.05 (precision 22%)**, vs the reference detector's
**74% far-recall / 76% overall recall**. Two structural causes: (a) at TW=3264 the far ball is ~3.6px —
at/below the detector's smallest stride (8px) and meaningless for IoU-mAP (a 2px miss → IoU≈0);
(b) the bootstrap training labels (from the reference detector) miss far balls, so there's little
far-ball signal to learn. Bbox regression is the wrong tool for a 3–8px ball.

**Decision:** Adopt a **ball-center heatmap + multi-frame (temporal)** detector for v4 with a
lightweight high-resolution-feature backbone; output a per-pixel center heatmap and peak-pick (x,y).
Why it fits us: removes the tiny-box / anchor / stride / IoU failure mode entirely; **exploits motion**
across consecutive frames (our **static camera** makes frame-differencing clean — a lever bbox
regression ignored); center-distance is the native metric (already our eval); **our far-label clicks
ARE heatmap targets** (Gaussian at the click — no bbox relabel); the perspective warp still helps
(scale-normalize + field-band crop → fewer pixels, ball ~uniform size). Detailed survey of candidate
architectures + the no-train baseline comparison are archived on **F:** (external research stays out
of the OSS repo).

**Edge constraint is non-binding:** requirement is 90 min @ 20 fps in <24 h = **~1.25 fps** (≈0.3 fps
at every-4th-frame). Lightweight heatmap trackers run far faster than this on CPU (tens–hundreds of
fps), so realtime is plausible while we optimize for ACCURACY (high input resolution, tiling) not
speed. Hard requirement: stay CPU-executable + export to ONNX/CoreML/TFLite — **no required GPU**.

**Next:** a no-training baseline of a pretrained heatmap model on the Irondequoit clip vs the 74%
reference, then fine-tune on our warped frames + human far-ball labels. The nano bbox run (12%
far-recall) stands as the recorded bbox baseline.

---

## 2026-06-15: `target_width` is a swept speed/accuracy knob (the 1280 warp default is wrong for v4)

**Context:** `field_warp.build_field_warp` resizes the warped band horizontally to `target_width`
(vertical scaled by the same `target_width/src_w` ratio). The module default
`DEFAULT_TARGET_WIDTH=1280` is a 6× horizontal downscale from 7680 → a ~0.08 MP image that crushes a
far ball from ~8.5px to ~1.4px — too few pixels for reliable far-ball detection. The earlier "~0.08 MP / fits-on-G:" sizing came from this default and was wrong.

**Decisions:**
- **`target_width` is the central speed/accuracy trade-off, not a fixed value.** Ideal is high-res
  (TW≈5120–7680 → ~1.2–2.7 MP warped frames; far field full-res, near field vertically compressed).
  We **sweep** TW ∈ {3264, 5120, 7680} and pick the **lowest** that still **beats the reference model on
  far-ball recall** at acceptable speed.
- **Match train + infer resolution.** Training at one TW and inferring at a lower one shrinks balls
  below the learned scale → under-detection (train-test resolution discrepancy / FixRes). Compare
  matched `(train@TW, infer@TW)` pairs; explore downscaling via a short FixRes fine-tune at the
  target TW, not by inferring a high-res model low.
- **Two halves:** the speed axis is measured now (I/O benchmark); the accuracy axis (far-ball recall
  vs the reference model at each TW) is the downstream resolution experiment that selects the production TW.
- At ~2.7 MP/frame the pre-decoded set is hundreds of GB→>1 TB and does **not** fit on G:, so
  shard-rotation streaming (`warped_pack.ShardRotator`) is required.

---

## 2026-07-02: Game-start / trim default = phase_detection (confirmed live)

**Context:** STATUS.md (2026-06-30) left an OPEN DECISION — flip the game-start/trim default to the
phase detector, or keep NTFY and use phases for post-trim display only. The trim-safety bar was met
(gate `ko_trustworthy`, backup 60s; every trusted, non-truncated KO is early/tiny, within the 60s
margin); the residual gap is display-quality accuracy (~64% on combined/untrimmed video), which the
S3 verify-loop + human-verify catches.

**Decision (Mark, 2026-07-02): the default is `phase_detection`.** This was already the shipped state
on `main` — `[PROCESSING] game_start_method = phase_detection` has been the default since S1
(`55bf501`), refined by `a97503b` (60s backup, decoupled from the NTFY 240s), `fedf4b6` (gate =
`ko_trustworthy`, not `ok`), `6b72586` / `5a9f23a` (truncated-start), `8b020e2` (parent event-tap
anchors). Reolink-only; Dahua and any rejected / low-confidence fit fall back to the NTFY walk, so
behavior is never worse than NTFY. This entry records the decision as made and supersedes the
"suspended, stays NTFY" note in PHASE_DETECTION_INTEGRATION.md (2026-06-18). Verified 2026-07-02: 131
phase / NTFY / trim / reprocess unit tests green.

---

## 2026-06-30: Truncation representation — explicit start/end booleans in game.json

**Context:** Some games' recording missed the kickoff (camera started after KO) or the final whistle
(stopped early). These have clamped GT boundaries (KO=0:00 or END=fulldur) that aren't real whistles,
so they're excluded from train/val/eval. We only had `truncated` (bool) + `truncated_reason` (a
comma-joined string `"start@0:00"`/`"end@fulldur"`); telling start- from end-truncation meant parsing
that string, and the writer wasn't even in the repo.

**Decision:** Canonical truncation representation in `game.json`, set by
`training/data_prep/trunc_flag.py` (now in the repo):
- `truncated` (bool) — overall = start OR end.
- `truncated_start` (bool) — **kickoff missing**; `first_half.start` clamped to `[seg0, 0]` (0:00).
- `truncated_end` (bool) — **final whistle missing**; `post_game.start` at ~full duration.
- `truncated_reason` (str) — human detail only (`"start@0:00"`, `"end@fulldur"`).

Code that must differentiate reads the **booleans**, never parses `truncated_reason`. Detection is
GT-derived: kickoff `<15s` ⇒ start-truncated; end `>fulldur−15s` ⇒ end-truncated. Run `trunc_flag.py
--write` after editing GT (e.g. clamping a KO to 0:00). All reolink games backfilled 2026-06-30.

---

## 2026-06-12: Field-outline wired into the plugin pipeline as a `field_detect` step

**Context:** The field-outline model (EXP-008; v2, trained on labels from a reference model) needed to actually drive homegrown ball tracking + rendering. The pipeline's track and render steps already consume a `field_polygon_path` manifest artifact (location filtering, mount-tilt/leveling derivation, off-field rejection, pan bounds) — but nothing produced it automatically.

**Decisions:**
- **New `field_detect` pipeline step** (`video_grouper/pipeline/steps/field_detect.py`), inserted `stitch_correct → field_detect → detect → track → render` in the homegrown preset. Runs the field-outline model on a few sampled frames and keeps the **highest-confidence** polygon (the field is static per fixed camera, so one polygon serves the game). Writes `field_polygon.json` and records `field_polygon_path` in the manifest.
- **The polygon is a required artifact with a neutral default, not an optional one.** With no model configured (or no usable polygon found) the step writes the **full-frame rectangle** (`source: "full_frame"`), and render synthesizes the same default if the manifest has no polygon at all. The full frame is the neutral element of the geometry: centred base pitch, full vertical extent, full pan range, derived mount tilt ≈ 0, and the off-field filter keeps every in-frame detection — one code path whether or not a real field was found.
- **Same two-source loading as the ball model**: `model_key` (TTT-licensed — ships as a **free** TTT-provided model) or `model_path` (local plaintext, dev/community). The shared license-acquisition path moved to `pipeline/steps/licensed_model.py`, used by both `detect` and `field_detect`. No model binary or seeded model identifier in the OSS repo, per policy.
- **No detect-side filtering and no render-side framing logic in this step** — the earlier provider-era draft filtered detections in detect and recentred the crop in render; both are superseded by the pipeline's existing design (track's re-sweepable `track_field_margin` filter, render's polygon-derived geometry). The step only *produces* the polygon.

**Trade-off:** One model load + a few-frame inference per game (cheap, once per game). The full-frame default changes render's no-model behaviour from the hand-tuned config fallbacks (`render_view_pitch_deg`, `render_mount_tilt_deg`, `render_field_half_pitch_deg`) to polygon-derived neutral values — intentional: the polygon is the single source of framing truth.

---

## 2026-06-11: Field-boundary model (field_outline v2) trained on labels from a reference model

**Context:** The 10-point field-boundary polygon (used to mask off-field ball detections and to drive the broadcast camera) needed an in-house model. field_outline v2 was trained on labels from a reference model over our games; it is not open-released, and v3 (human-set polygons) replaces it. Built as standalone tools (`training/field_outline/` + `training/cli/{generate,train,eval,export}_field_outline.py`), not yet wired into the pipeline task system.

**Decisions:**
- **Direct 10-keypoint regression** — not heatmaps, segmentation, or YOLO-pose; the exported graph keeps the existing `field_detector` I/O.
- **ResNet18 backbone + dual heads** (20-dim coords, 10-dim scores); ImageNet normalization is baked into `forward` so the net takes the same `[0,1]` RGB input `field_detector` already feeds — the exported `.onnx` is a **drop-in** with zero downstream changes. `mobilenet_v3_small` kept as a fallback flag if ResNet18 memorizes.
- **Score head preserves the `mean(scores) >= 0.70` gate semantics** that downstream code relies on.
- **Store every labelled frame** — never discard low-score/indoor frames (irrecoverable).
- **Split by placement (team, venue), never by frame.** The camera is fixed per game, so a frame-level split leaks. Same-named venues across teams stay separate (Flash-"Home" ≠ Heat-"Home"); identical same-team fields merge by median-polygon IoU > 0.85.
- **Augmentation is the primary overfitting defense** (~20 distinct placements): random crop + aspect jitter, horizontal flip with keypoint index remap, photometric, synthetic occlusion.
- **Reolink only** (7680×2160). Dahua 4096×1800 footage is excluded for camera-geometry consistency.

**Trade-off:** A model trained on labels from another model inherits that model's systematic errors. Human-corrected polygons (the existing `"source":"human"` flow) are the path past that.

---

## 2026-04-15: Single canonical deploy script for remote workers

**Context:** Laptop worker kept dying after reboots and couldn't restart. Root cause: 3 conflicting scheduled tasks (`GPUWorker`, `LaptopWorker`, `PipelineWorker`) each pointing to different hand-edited bat files with wrong credentials, wrong CUDA paths, and TOML backslash escaping bugs. Each time someone fixed a problem they created a new bat/task instead of fixing the canonical deploy script.

**Decision:** `training/worker/deploy_worker.ps1` is the ONE AND ONLY way to deploy remote workers. It handles everything: code sync, config generation (with correct TOML UNC path escaping), startup bat generation, pip dependencies, scheduled task cleanup + registration, and post-deploy verification. Never create bat files, scheduled tasks, or edit configs by hand on remote machines. If a worker stops, re-run the deploy script.

**Trade-off:** Requires PS remoting enabled on remote machines. No support for partial updates — always does a full redeploy. This is intentional: idempotent full deploys are more reliable than incremental patches.

---

## 2026-04-14: Per-game field boundary replaces row-based spatial filter

**Context:** Trajectory building used `row >= 2` exclusion as a crude proxy for "off-field." This missed off-field detections in rows 0-1 and excluded legitimate on-field detections in row 2. Ball trajectory coverage was only 0-5% across all games, partly due to off-field noise polluting trajectory fragments.

**Decision:** Per-game field boundary polygon stored in manifest metadata (`field_boundary` key). Three-tiered detection: ONNX keypoint model (primary, proven on 9 games) → Sonnet vision fallback → human annotation. Trajectory building requires a valid polygon — skips if none available. Uses **soft filtering**: on-field and near-off-field (within 150px) kept, far-off-field excluded. This preserves throw-in/goal-kick continuity per the field-mask-must-be-soft principle.

**Impact:** Row-based `row >= 2` filter removed. Games need a field polygon before trajectory building runs. Human can draw/adjust polygons via annotation app Field tab.

---

## 2026-04-07: SQLite manifest + pack files replace loose tile/label files

**Context:** 7.7M loose JPEG tiles across 39 games on HDD. `os.listdir` on 300K-file directories takes 5+ minutes. Label files (500K .txt) are equally slow to scan. Everything is I/O-bound on HDD random reads.
**Decision:** Single `manifest.db` (SQLite WAL mode) as the source of truth for all tiles and labels.
- Schema: `games → segments → frames → tiles → labels` hierarchy
- Tile inventory: every .jpg cataloged with game_id, segment, frame_idx, row, col
- Pack files: all tiles for a segment concatenated into one `.pack` binary file, manifest stores (pack_file, pack_offset, pack_size) per tile
- Labels: YOLO bounding boxes stored in labels table (replaces 500K .txt files)
- Verification: `verify_tiles.py` queries manifest instead of scanning filesystem (~2ms vs ~5 min/game)
- Benchmark: pack file reads 245x faster than loose file reads on HDD (21K tiles/sec vs 29/sec cold)
**Trade-off:** One-time migration cost (~5hrs catalog + ~20hrs pack). DB is ~2GB. Pack files are same total size as loose files but 6 files per game instead of 300K.
**Files:** `training/data_prep/manifest.py`, `training/data_prep/verify_tiles.py`

## 2026-04-07: ONNX labeling writes to local manifest.db, merged on server

**Context:** Remote machines (FORTNITE-OP, laptop) run ONNX detection but can't directly write to the server's manifest.db.
**Decision:** `label_job.py` writes detections to a local `manifest.db` on the remote machine. After labeling completes, transfer the DB to the server and merge via `manifest merge`. Auto-backup before merge.
**Trade-off:** Extra transfer + merge step, but keeps the remote script self-contained (no network DB dependency during inference).
**Files:** `training/distributed/label_job.py`, `training/data_prep/manifest.py` (backup_db, merge_labels_from)

---

## 2026-03-31: Distributed tiling — laptop CPU helps while GPU trains

**Context:** 26 games need tiling, server takes ~30 min/game = ~13 hours alone. Laptop GPU is busy training but CPU is idle.
**Decision:** mass_tile.py supports `--remote` mode. Laptop reads video from network share, tiles locally, writes tiles to server's D: via share. Lock files (`.locks/{game_id}.lock`) prevent both machines from tiling the same game. 2-hour stale lock timeout.
**Trade-off:** Network I/O (~100 MB/s gigabit) is slower than local D: for video reads, but it's free CPU cycles. H.264 decode is CPU-bound anyway.
**Commands:**
- Server: `uv run python -m training.data_prep.mass_tile`
- Laptop: `uv run python -m training.data_prep.mass_tile --remote \\192.168.86.152\video \\192.168.86.152\training`

## 2026-03-31: Use YOLO26 for v3 training (upgrade from YOLO11)

**Context:** YOLO26 (Jan 2026) adds Small-Target-Aware Label Assignment (STAL) and Progressive Loss (ProgLoss) — built-in improvements for small object detection. Our ball is 8-40px, exactly the target scenario. SoccerDETR paper showed +3.2% ball mAP from scale-aware loss.
**Decision:** Switch from `yolo11n.pt` to `yolo26n.pt` for v3. Already available in our ultralytics 8.4.27 install — no package changes needed.
**Alternatives:** Custom Scale-Aware Focal Loss on YOLO11 — rejected because YOLO26 provides this natively.

## 2026-03-31: v3 is a continuous improvement loop, not a one-shot build

**Context:** Previous versions (v1, v2) tried to get labels right THEN train. This led to weeks of label work before any training started.
**Decision:** v3 starts training with imperfect labels from all 35 games. Human-in-the-loop and Sonnet fill gaps as training runs. Each model iteration finds more balls, reducing gaps. The loop converges naturally.
**Reason:** 4x more data with okay labels beats 1x data with perfect labels. The continuous loop means label quality improves alongside model quality.

## 2026-03-31: Game IDs include timestamp suffix for same-date games

**Context:** Two Flash games on 2025.05.04 produced duplicate game_ids (`flash__2025.05.04`).
**Decision:** Append HHMMSS from folder name when a time component exists (e.g., `flash__2025.05.04_031801`).
**Alternatives:** Sequential suffix (_a, _b) — rejected because timestamp is self-documenting and stable.
**Impact:** Renamed `flash__2025.06.02` to `flash__2025.06.02_181603`. Updated OLD_TO_NEW mapping.

## 2026-03-31: Frame extraction every 4th frame (not 8th)

**Context:** Previous `process_batch.py` used `FRAME_INTERVAL = 8` (~3 fps from 24.6 fps source).
**Decision:** Use `FRAME_INTERVAL = 4` (~6 fps) for denser coverage and more continuous ball tracking.
**Impact:** 2x more tiles per game, 2x more training data, ~2x longer tiling time.

## 2026-03-31: Recursive segment search for tournament games

**Context:** Tournament game folders have sub-folders (Game 1/, Game 2/, Game 3/) with [F] segments inside. Registry scanner only searched top level, missing all tournament games.
**Decision:** Changed `gdir.iterdir()` to `gdir.rglob("*.mp4")` in `build_registry()`.
**Impact:** Found 3 new games: Hershey Tournament (17 segs), and correctly detected Heat Tournament + Clarence Tournament.

## 2026-04-13: Upside-down game handling — `needs_flip` flag

**Context:** 9 games (May–June 2024) were recorded with the Dahua camera mounted upside down. Some have corrected `-raw.mp4` files but we don't use them — we always process the individual `[F]` segment files and flip in code.

**Decision:** The game registry has a `needs_flip INTEGER DEFAULT 0` column. When `needs_flip=1`:

1. **Tiling** (`tile.py:288`): `cv2.flip(frame, -1)` before cutting tiles → tiles are right-side up
2. **Labeling** (`label.py:161`): `cv2.flip(frame, -1)` before ONNX inference → detections are in right-side-up coordinates matching the tiles
3. **Prescan** (`label.py:268`): also flips before sampling frames for game detection

The flip is carried via the task **payload** (`{"needs_flip": true}`), built by:
- Orchestrator `_build_payload()` for both `tile` and `label` tasks (reads from game registry)
- CLI `cmd_enqueue()` also reads from registry when manually enqueueing

**Critical:** If a task is enqueued WITHOUT a payload (e.g., old queue items, direct DB insertion), `needs_flip` defaults to `False` and flipped games will be processed upside down. Always enqueue through the orchestrator or CLI.

**Flipped games (as of 2026-04-13):**
- `flash__2024.05.01_vs_RNYFC_away`
- `flash__2024.05.10_vs_NY_Rush_away`
- `flash__2024.06.01_vs_IYSA_home`
- `flash__2024.06.02_vs_Flash_2014s_scrimmage`
- `heat__2024.05.13_vs_Byron_Bergen_home`
- `heat__2024.05.19_vs_Byron_Bergen_home`
- `heat__2024.05.28_vs_Chili_home`
- `heat__2024.05.31_vs_Fairport_home`
- `heat__2024.06.04_vs_Spencerport_home`

**Files:** `training/pipeline/registry.py` (schema), `training/pipeline/orchestrator.py` (`_build_payload`), `training/tasks/tile.py` (flip at line 288), `training/tasks/label.py` (flip at lines 161, 268), `training/pipeline/__main__.py` (`cmd_enqueue` payload)

## 2026-03-30: Game naming convention

**Context:** Games had inconsistent IDs (old: `flash__06.01.2024_vs_IYSA_home`, tournament: `heat__Heat_Tournament`).
**Decision:** Standardized format: `{team}__{YYYY.MM.DD}_vs_{opponent}_{location}`. Teams lowercase, double underscore separator, date in sortable YYYY.MM.DD, single underscore between words, no spaces/parens.
**Impact:** Renamed all existing tile/label directories. Added OLD_TO_NEW mapping in game_registry.py.

## 2026-03-29: 3-class detection (game_ball / static_ball / not_ball)

**Context:** Binary ball/no-ball lost the distinction between the active game ball and static balls on sidelines (cones, spare balls, equipment).
**Decision:** Trajectory analysis classifies detections. Moving trajectory (path_length > 50px or max_speed > 20px/frame) = game_ball. Trajectory ≥3 frames but barely moves = static_ball. Isolated 1-2 frame detection = not_ball. QA verdicts override trajectory classification.
**Result:** 272K game_ball, 116K static_ball, 93K not_ball labels.
**Alternatives:** Binary detection + field mask filtering — rejected because field masks are imprecise and we lose sideline context.

## 2026-03-28: Independent workers replace Dask coordinator

**Context:** Dask dashboard websocket flooding DOSed the scheduler event loop. Workers disconnected every time coordinator restarted. Single point of failure.
**Decision:** Filesystem-based job queue (`jobs.py`) with independent workers. Jobs are JSON files in pending/active/done/failed directories. Atomic claim via `os.rename`. No coordinator process needed.
**Alternatives:** Ray — doesn't support Windows. Celery — too heavy for 3 machines. Dask — tried, failed due to dashboard bug and SPOF design.

## 2026-03-27: Tar shards for dataset portability

**Context:** Copying 275K individual tile+label files over network took hours and had high failure rate. SMB random I/O on USB drive was 5 MB/s.
**Decision:** Package dataset into ~200 MB tar shards organized by split/game/zone. Sequential reads, one file copy per shard, extract locally before training.
**Alternatives:** SQLite database per game — considered but YOLO expects filesystem layout. WebDataset streaming — considered for future.

## 2026-03-26: Relay training (server always trains, helpers preempt)

**Context:** 3 machines available but kids use 2 of them for gaming. Need server to always be productive, helpers to train when idle.
**Decision:** Server trains continuously with `train_relay.py`. When a faster GPU (laptop RTX 4070 or Fortnite-OP RTX 3060 Ti) becomes available, it preempts server training after current epoch via lock file + heartbeat.
**Alternatives:** Round-robin scheduling — rejected because server GPU should never be idle.

## 2026-03-22: Dataset uses folder structure, not train.txt file lists

**Context:** YOLO supports both `train.txt` (file lists) and folder-based dataset layout.
**Decision:** Use `images/{train,val}/{game}/` with NTFS hardlinks to tiles that have matching labels. YAML config uses folder paths.
**Reason:** Folder structure is simpler to maintain, YOLO creates .cache on first scan, no file list management.
**Impact:** Train: 348K tiles (13 games), Val: 46K tiles (2 games).

## 2026-03-22: Exclude upside-down games from v2 training

**Context:** `flash__2024.06.01_vs_IYSA_home` and `heat__2024.05.31_vs_Fairport_home` recorded with camera mounted upside down (sky at bottom, spectators at top).
**Decision:** Exclude both from v2 training dataset. For v3, include them with corrected video or code-flipped tiles.
**Reason:** Including upside-down frames would confuse the model about field orientation.

---

## 2026-04-09: HTTP API-only architecture for pipeline

**Context:** Multiple machines (server, laptop, FORTNITE-OP) need to coordinate work. Direct SQLite access from remote machines causes corruption.
**Decision:** Only the PipelineAPI process touches SQLite (registry.db, work_queue.db). Workers communicate exclusively via HTTP API. SMB shares are for bulk file transfer only (packs, manifests, videos).
**Trade-off:** Extra HTTP round-trips, but eliminates all SQLite concurrency issues.
**Files:** `training/pipeline/api.py`, `training/pipeline/client.py`, `training/worker/worker.py`

## 2026-04-09: Sonnet QA with Claude CLI for ball detection verification

**Context:** ONNX model produces many false positives (~85% NOT_BALL). Need automated QA before training.
**Decision:** Use `claude -p` CLI with Sonnet model to verify detections. Build 3x2 grid composites of tiles, ask Sonnet BALL/NOT_BALL for each. ~10s per grid, 120 tiles per game, included in Claude Max subscription.
**Trade-off:** Slower than a dedicated classifier, but zero additional cost and high accuracy.
**Files:** `training/tasks/sonnet_qa.py`

## 2026-04-10: Per-segment tiling — skip concatenated videos

**Context:** Video directories contain both individual segment files (`18.30.10-18.46.58[F][0@0][215198]_ch1.mp4`) and concatenated full-game videos (`flash-iysa-home-raw.mp4`, `combined.mp4`). Concatenated videos produce 100GB+ packs that fill the SSD.
**Decision:** Only tile files with `[F]` or `[0@0]` markers in the filename. Skip all others. Individual segments cover the same footage in manageable ~15-20GB chunks.
**Files:** `training/tasks/tile.py` (skip filter at line ~60)

## 2026-04-10: Legacy label remapping — raw frame indices to per-segment

**Context:** Legacy labels reference concatenated "raw.mp4" frame numbering (e.g., frame_idx=98444). New tiles use per-segment numbering (e.g., frame_idx=22694 within segment 4). Frame indices map cleanly via cumulative offset table.
**Decision:** `remap_legacy_labels()` builds offset table from individual segment .mp4 files, remaps label tile_stems and tile frame indices in the manifest. Both tiles and labels end up using per-segment frame numbering.
**Files:** `training/data_prep/game_manifest.py` (`remap_legacy_labels()`)

## 2026-04-11: F: as permanent pack archive, D: as serving tier

**Context:** D: (HDD, 1.9TB) can't hold all pack files (~80GB/game × 30+ games = 2.4TB). F: (USB, 15TB) has ample space.
**Decision:** Pack lifecycle: create on G: SSD → push to D: (for SMB serving) → archive to F: (permanent) → clean D:. When a task needs packs, `server_packs()` auto-restores from F: to D:. Remote workers access D: via SMB; they never see F:.
**Manifest convention:** `pack_file` column always stores D: paths. The system transparently stages from F: when D: copies don't exist.
**Trade-off:** Extra copy F:→D: when accessing old games. But D: stays small and we never run out of space.
**Files:** `training/tasks/io.py` (`server_packs`, `cleanup_server_packs`), `training/tasks/tile.py` (archive step), `training/data_prep/manifest_dataset.py` (`_resolve_pack_path`)

## 2026-04-11: Python 3.13 standardized across all machines

**Context:** Server had 3.13, laptop had 3.12. CUDA DLLs were available in system Python's PyTorch installation but not in the uv venv's PATH.
**Decision:** All machines use Python 3.13. Worker startup bat files add `C:\Python313\Lib\site-packages\torch\lib` to PATH for CUDA 12 DLLs (cublas, cudnn, cufft, etc.). No separate CUDA toolkit installation needed — PyTorch bundles everything.
**Files:** `training/pipeline/run_laptop_worker.bat`, worker pyproject.toml (`requires-python = ">=3.13"`)

## 2026-04-11: Flywheel improves training data, not labeling model

**Context:** The pipeline uses an external ONNX model for initial ball detection labels. Our trained model may or may not be better.
**Decision:** The flywheel cycle improves the training DATASET, not the labeling model:
1. External ONNX labels (`source='onnx'`) — baseline, always preserved
2. Sonnet QA verdicts (`qa_verdict`) — automated verification, accumulates
3. Human reviews (`source='human_gap_review'`) — highest-value labels from trajectory gaps
4. Training uses all verified data to build our model
5. Our model is only deployed for labeling if it demonstrably outperforms the external model on the human-verified test set

Label sources are tracked separately so we can always compare model performance against ground truth. We never overwrite external model labels — QA verdicts and human labels are additive.
**Files:** `training/data_prep/game_manifest.py` (labels table: source, qa_verdict columns)

## 2026-04-11: Ball track length is the ground truth metric

**Context:** Multiple metrics could indicate model quality — precision, recall, mAP, false positive rate. But the purpose of the model is to track the game ball continuously.
**Decision:** The primary metric is **verified game ball track length** — the longest continuous trajectory confirmed by the human reviewer, measured as a percentage of total game time. This directly measures what we care about: can the model see the ball throughout the game?
- Sonnet QA helps filter false positives but isn't perfect
- Only human verification of the trajectory confirms ground truth
- Retraining is valuable when track gaps exist that new labels could fill
- The flywheel naturally converges: longer tracks → fewer gaps → fewer human reviews → less retraining needed → done
**Trade-off:** Harder to measure automatically than mAP. Requires trajectory building + human review to evaluate. But it's the metric that actually matters for the automated camera-framing use case.

## 2026-07-01: Phase-detection trim backup decoupled from the NTFY buffer (60s)

**Context:** Decision 8 reused the NTFY walk's `GAME_START_BACKUP_SECONDS = 240` (4 min)
as the trim backup for the phase-detection path (`start_time_offset = KO − backup`). That
4-min value is intrinsic to the NTFY flow — it polls the human every 5 minutes, so a "Yes"
means kickoff was within the last 5 min, and it backs up 4 min to be sure the trim lands
before kickoff. The phase detector resolves kickoff far more precisely (trusted, non-
`truncated_start` fits are early or tiny, worst observed −42s), so 4 min leaves ~3 extra
minutes of pre-game warm-up in every trimmed/uploaded/AutoCam-processed video for no gain.
Verified live on 6/15 (heat vs Irondequoit): true KO ≈76s, so a 4-min pad trims from 0:00.
**Decision:** Decouple the two. The NTFY walk keeps `GAME_START_BACKUP_SECONDS = 240`
(tied to its poll cadence — do NOT tighten). The phase path gets its own
`PHASE_KO_TRIM_BACKUP_SECONDS = 60` (env-overridable, `video_grouper/task_processors/phase_game_start.py`).
60s stays trim-safe with margin over the worst observed trusted error (−42s), only the
LATE-KO direction is dangerous, and the `truncated_start` guard (decision 8) still blocks
the sole late-trust source. Precision for tight consumers lives in the phase_* offsets
pushed to TTT (S2), not the coarse trim point.
**Trade-off:** ~18s of margin over the worst observed trusted error (vs ~200s before) — a
future trusted KO late by >60s would mis-trim, but the detector's trusted errors are early
by construction and `ok:false`/`truncated_start` fits fall back to the NTFY walk. Amends
decision 8 in `PHASE_DETECTION_INTEGRATION.md`.
**Files:** `video_grouper/task_processors/phase_game_start.py`,
`video_grouper/task_processors/tasks/ntfy/game_start_task.py`, `tests/test_phase_game_start.py`

## 2026-07-01: Auto-trim gate = ko_trustworthy (not ok); accept rare truncated silent mis-trim

**Context:** The game-start resolver auto-trimmed only on `ok` (whole-fit plausible), sending every
`ok=False` game to the NTFY walk — including games with an exact kickoff-whistle KO whose only failure
was HT/2H (05.27, 06.06-Sullivan: KO -1s, ok=False, localized). We only trim on KO, so `ok` is the
wrong gate. The detector already exposes `ko_trustworthy` (KO whistle/kick-anchored + localized +
not-far) for exactly this. Investigation established that **truncated-start recordings cannot be
distinguished from real games** by any available signal — no reliable schedule (camera set up early /
torn down late), and field-dip / block-onset / pre-block density / structural asymmetry all overlap
completely (05.27 real and 05.09 truncated are identical: both ok=False, asym~16, localized ~8min).
The design principle (Mark): getting a human's attention is the expensive step (0→1 interaction >>
1→N taps), so auto-proceed with zero taps whenever the detector is confident, and spend attention
only when it is not.
**Decision:** Gate auto-trim on `ko_trustworthy`, not `ok`
(`video_grouper/task_processors/phase_game_start.py`). Accept the trade-off (option B): a truncated-
start recording reads as `ko_trustworthy` and will silently mis-trim (rare), caught by the post-
detection verify loop (S3) or a viewer — rather than force a confirmation on every game to catch it.
Effect on the 14-game combined GT set: auto-trim (no-tap) 7 → 9 real games, all within 60s (worst
-42s, early); 2 truncated games (05.09, 06.06-Fairport) silently mis-trim (accepted); the rest
(03.21 no-whistle, 05.30 warm-up-whistle, 05.28/West_Seneca not-localized) stay `ko_trustworthy`=False
→ NTFY.
**Trade-off:** rare silent truncated mis-trim in exchange for never interrupting a confident game.
Reversible (flip the gate back to `ok`). Supersedes the never-implemented "truncated_start guard"
in decision 8 (that guard required a `truncated_start` flag that does not exist in the live pipeline
and cannot be derived in-detector). **Fast-follow:** replace the NTFY 5-min walk fallback with a
single detector-seeded "is this the kickoff?" confirmation (the S3 verify, moved ahead of the trim).
**Files:** `video_grouper/task_processors/phase_game_start.py`, `tests/test_phase_game_start.py`

## 2026-08-06: One completion watermark decides downloads; archiving becomes a pipeline step

**Context:** Archiving five published July games from `D:` to `F:` made the camera poller
re-download all of them. Every "do we already have this?" test soccer-cam had asks the local disk —
the incremental pass reads the group's `state.json` via `is_file_in_state`, and the reconcile pass
stats the `.mp4` — and archiving deletes both on purpose. A finished, published game therefore
answers "never seen it". Mark's framing was that the record of what we've handled was stored next to
the bulk data we intend to delete; that is exactly right for `state.json` (per-group), though the
high-water mark itself was already central (`camera_state.json` at the storage root) and did survive.

The mark could not settle it anyway, because it advanced at **discovery**: `camera_poller.py`
recorded it immediately after files were queued, before a byte was downloaded, so a download that
never completed was never queried again. That is the 2026-06-15 loss, and it is why
`max_lookback_hours` and the reconcile pass existed at all — both were patches over a mark that did
not mean what its name said.

**Decision:** Make it mean it. The watermark is the newest recording end time `T` such that *every*
recording at or before `T` is settled, and it only ever moves forward. "At or before the watermark"
therefore means finished, so the poller stops asking the disk anything. Enforced directly in the
discovery loop, not merely via the query range — cameras return recordings that overlap the window,
so a game straddling the boundary comes back regardless. Reconcile is bounded below by it: on-disk
completeness is the right question only for work we still owe. `max_lookback_hours` is removed (it
only ever skipped a stale watermark forward, silently dropping what it skipped); first run scans a
year, since neither camera backend can list "everything" and both return `[]` if handed `None`.
Retries that exhaust can mark the file `abandoned` via a new `on_item_permanently_failed` hook, so
one recording the camera has deleted cannot pin the watermark and every later game behind it —
but **only when the camera confirms it is gone** (it answers a listing for the file's window, or up
to now if that is empty, and the file is not in it). Exhausting three fast retries proves nothing on
its own: a full disk or a timeout would otherwise settle real footage forever. Every uncertain
outcome (unreachable, listing failed or empty — both backends return `[]` on error) leaves it
`download_failed`, which the StateAuditor re-queues each pass, holding the watermark meanwhile.

The watermark is **per camera**: each poller counts only recordings whose discovery-time
`camera_name` is its own (pollers share one storage path, and another camera's settled work must not
carry this camera's mark past footage it never discovered). Pre-attribution recordings count on a
single-camera install; with several cameras they may hold a mark back but never push it forward. A
group the StateAuditor treats as past download (`combined` … `archived`, `not_a_game`) settles every
file in it — the poller imports the same set — because a stale non-terminal entry there is never
re-queued or abandoned and would otherwise hold the mark forever. `max_files_per_poll` caps files
*queued*, not files listed: while the mark is held, the same known files re-listed every poll used
to fill the cap and starve discovery of anything newer.

Archiving becomes a real pipeline step (`ArchiveProcessor`, post-`complete`, `[ARCHIVE]`) rather
than an ad-hoc script: copy → verify SHA-256 → record `archived` → delete, in that order, with
`state.json` deleted last.

The setting is a **disposition**, `after_upload = keep | copy | move | discard`, not a
copy-to-a-second-location flag with a delete toggle. Mark's correction: "archiving to a separate
location should be a configurable option, not a requirement for everyone." The first design forced a
two-location model, so a single-drive install — the one most likely to fill up — could not use the
feature at all. The two real questions are independent: keep a second copy (`path`), and reclaim the
working drive. `discard` answers the single-drive case (YouTube is the archive) and refuses unless
the group carries a recorded YouTube video id, since those files are then the only copy. `copy`/`move`
with nowhere to put games is a config-load hard failure rather than a silent no-op.

Archive roots are **per-team** and configured, never derived: `archive_path` in each team's
`[TEAM.<key>]` section, found through `Config.team_for` / `resolve_team` like every other per-team
setting (2026-08-22 "one `[TEAM.<key>]` section per team"; an `[ARCHIVE.PER_TEAM]` map with its
own matching rule existed only in pre-release builds of this PR, and a config still carrying it
refuses to load rather than silently falling back). `resolve_team` already handles the live name
(`BU14 - Guzzetta`) against a short alias, exact before substring, longest identifier winning — so
two teams sharing a word are not filed into each other's archive, which followed by deleting the
original is unrecoverable. Verified against the live layout 2026-08-07 — `F:\Heat_2012s`,
`F:\Heat_2013s`, `F:\Flash_2013s`, holding `2026.07.12 - vs Niagara Falls Soccer Club (away)`.
The root is not derivable from the team name (match_info says "Guzzetta", the root is `Heat_2012s`),
and one account carries two Heat age groups that must not be mixed, so a game whose team has no root
(and no `[ARCHIVE] path` fallback) is refused rather than filed under another team's archive.
Each archive folder is owned by one source group (a marker written before the first copy): two games
the same day against the same opponent share a name, and the second gets `(2)` instead of being
copied over the first's only copy. The earlier name
`delete_after_verify` was rejected for encoding an invariant as an option — we never delete without
verifying, so the name implied a `delete_before_verify` mode that must not exist. The ordering is the point. The ad-hoc version deleted first and
recorded nothing; interrupted by a dropped remote session it left a group whose `state.json` still
said `combined`, which the pipeline read as mid-processing — it blanked `match_info.ini` to a stub
and would have re-rendered and re-uploaded an already-published game. The step also **hard-refuses**
to archive a group the watermark has not passed (the minimum over the configured cameras that
recorded it — a removed camera's stale mark must not pin it), since doing so is precisely what lets
the poller rediscover it; likewise a group that is not `complete`, one with no recording end time
to check, and a relative or missing group path. An `archived` group still on disk (a delete that
failed partway) is finished on retry, back through copy + verify, rather than reported done.

**Trade-off:** the watermark is a single scalar, not a per-file ledger, so it cannot express
out-of-order completion — a stuck recording holds the line until it settles or is abandoned. That is
deliberate: it is strictly less state, and the contiguous-prefix rule is what makes archiving
structurally unobservable to the poller. A per-file central ledger was considered and rejected as a
new store to migrate and maintain that also reintroduces the "known ≠ downloaded" ambiguity PR #89
was written to kill.

**Not done here:** TTT's `/api/internal/device-link/high-water-mark` returns
`max(recording_start)` over *all registered* recordings, and registration happens at discovery — the
same flaw. TTT does hold a full per-recording record (`pipeline_steps[]` with per-step status), but
soccer-cam has no endpoint to read it back as a set, only that scalar. Making TTT's watermark
completion-aware is a cross-repo change, deliberately deferred; the local watermark is the same value
and the same semantics either way. Note this would reverse `ttt_reporter.get_high_water_mark`'s
stated intent ("Supplementary — used for remote visibility, not for local decisions").

**Files:** `video_grouper/task_processors/camera_poller.py`,
`video_grouper/task_processors/archive_processor.py`,
`video_grouper/task_processors/tasks/archive/archive_task.py`,
`video_grouper/task_processors/base_queue_processor.py`,
`video_grouper/task_processors/download_processor.py`,
`video_grouper/task_processors/state_auditor.py`,
`video_grouper/task_processors/upload_processor.py`, `video_grouper/utils/config.py`,
`video_grouper/config.ini.dist`, `tests/test_camera_poller.py`, `tests/test_archive_processor.py`,
`tests/test_download_processor.py`, `tests/test_upload_processor.py`

---

## Decision: ship the seam auto-measure as a refusing instrument, not a number generator (2026-08-19)

**Context:** five passes have tried to measure the Duo 3 stitch misregistration
automatically. Four built a detector for an object class (ball, person) and each
measured something else — grass texture, a parked car, a shirt, a pair of
shorts. This pass abandoned object detection for class-agnostic echo estimation:
inside the blend `s(x) = a·b(x) + (1−a)·b(x−d)` for *whatever* `b` is, so only
horizontal gradient and position in the corridor matter, never identity.

**What was established** (evidence kept outside this repo). Grey-level echo estimation fails its null: it recovers a synthetic `a`=0.5,
`d`=18 ghost injected into the same real grass at 0.23–0.57, but the real
corridor reads 0.03–0.06, and across 40 archived frames **seam median ÷ control
p90 = 0.68**. Chroma changes that — excluding L (mown grass *is* a luminance
texture), a target separates from grass by **9.7–13.3×** and from worst-case
foreground grass by **6.6–8.7×**. In the chroma channel frame 1104's profile
shows two lobes 17 px apart at amplitude ratio ~0.45, and a two-copy fit returns
**d = 18.0** (gain 1.99) against 1.06–1.19 for the three negative cases and four
control corridors — matching the hand-verified 17–19 px and `a` = 0.451.

**What is not established:** automatic candidate selection ranks by chroma and
on frame 1104 prefers a walking person, whose bands vote 21–35 px. A loose
agreement gate published their median, **25.5 px, against a hand-verified
17–19**. The disagreement is physical: the factory mesh nulls the ground plane,
so residual disparity scales with height above it, and a walking figure's boots,
shorts and head legitimately differ.

**Decision:** ship `vpe/seam_echo.py` + `POST /stitch/auto` as an instrument that
**proposes or refuses, and never applies**. The null is inside `measure()` and
cannot be skipped (identical fit at control corridors, pretending the seam is
there, so `a_pred` cannot refuse them for free); the agreement gate is tight
enough that every hand-verified case refuses rather than publishing a wrong
number; chroma distance is reported on every candidate as the audit trail the
previous four passes lacked. Applying still goes through `apply_calibration()`
via the existing `/stitch/apply`.

**Rejected alternative:** publishing the median anyway. A button that emits a
number which failed its own controls is worse than no button — that is exactly
how the previous four passes produced confident wrong answers.

**Consequences:** (a) scale does not rescue the grey-level version — averaging
more rows/frames averages more *unghosted* pixels; (b) a per-row `dx(y)` shear
cannot represent a height-dependent residual, since at one row the ground and a
person's head need different `dx`; (c) the calibration target should be flat and
single-height (a board, a sign, a cone), not a person — a person remains right
for the human-in-the-loop workflow and wrong for this measurement.

**Reversible:** widen/refine the `d` search (fits pinning at `D_MAX`=36 are not
measurements), estimate per row band, or — the clean lead — pull the two sensor
contributions separately (§14 question 1), which turns this from inferring an
unobservable mixture into direct registration.


---

## Decision: the seam editor starts from the camera's installed calibration (2026-08-19)

**Context:** Mark asked for the phone app to "pull the current mesh from the camera and apply that
to the snapshot ... show what the camera automatically generated". The premise needed correcting:
`cmd=Snap` already returns the **fused** panorama — the VPE warp and the stitcher have both run
before the JPEG exists, which is why the blend corridor is visible in it at all — so applying the
mesh to that image would apply it twice.

**Decision:** do not re-warp the snapshot. Instead (a) read the camera's real state on session start
— live mesh crc32, whether it still matches the on-camera factory copy, and `anchors.txt` if present
— and initialise the curve from it, labelled as the camera's state rather than as the operator's
edit; (b) show the *vendor's* solution as the per-row source-x displacement its mesh applies down
the seam column, which is the honest reading of "what the camera automatically generated".

**Consequences.** `dx = 0` **is** factory, because §7.1 stores the correction as anchors and
composes at every boot against the mesh the firmware just generated. So "reset to zero" and "back to
factory" were one button wearing two names; there is now **Back to factory** and **Back to camera
current**, two buttons with two meanings, and the third was removed rather than left ambiguous.

**Hazard found and surfaced, not fixed:** `apply_calibration` composes onto the *live* mesh while
the boot hook composes onto the *factory* mesh, so re-calibrating an already-calibrated unit yields
`factory ⊕ old ⊕ new` until the next reboot, when it becomes `factory ⊕ new`. `--require-baseline`
cannot catch it (the interactive path stamps the live crc it just measured). Recorded in
STITCH_CALIBRATION.md §16.5 and surfaced in the UI note; the fix belongs in `apply_calibration`,
which was left untouched here because it is live-verified and this change is read-only.

**Verified live** (read-only, 2026-08-19): live mesh crc32 `8514014a` == `factory_boot.bin`, no
`anchors.txt`, camera hook log `nothing is calibrated on this unit`; `factory_boot.bin` and
`factory_vpe0.bin` byte-identical (md5 `7ac18ef2…`); seam `s` at mid-row 0.70018 against the
independently documented 0.700.


---

## Decision: the interactive apply path picks its baseline the way the boot hook does (2026-08-19)

**Context:** `apply_calibration` composed onto the **live** mesh unconditionally, while
`S98_StitchCal` keeps `applied.sig` and composes onto the saved factory copy when the live mesh is
its own last write. On a unit already carrying a calibration that produced `factory + old + new`
interactively and `factory + new` after a reboot — the same stored anchors giving two different
meshes. `--require-baseline` could not catch it, because the interactive path stamps the live crc it
has just measured. It became urgent rather than theoretical the moment the editor started loading
the installed calibration as its starting curve: "load, nudge, apply" is precisely the doubling
sequence.

**Decision:** mirror the boot hook rather than invent a second scheme. `mesh_signature()` uses the
same byte range as `S98`'s `mesh_sig` (md5 of the table, 8-byte header skipped); if the live mesh
matches `applied.sig`, compose from the saved factory copy; write `applied.sig` after a successful
set so the two paths cannot drift apart. `tail -c +9` rather than `dd`, which `camsh` refuses.

**Rejected:** comparing the re-dump against the baseline crc in the ordering guard. That is only
correct on an uncalibrated unit; once our own correction is live it differs from the baseline by
exactly that correction, so it would refuse every legitimate re-calibration while still missing the
doubling. The guard now compares against the live signature observed at decision time, which is what
"did someone else move it" actually means.

**Verified live, writes included**, with expected crcs computed before writing: factory `8514014a`;
apply A → `9604929c`; apply A again → `9604929c` unchanged (old code would have written `3cdcb4aa`);
apply B → `83e3bedc` = factory+B, not `f18b0999` = factory+A+B. Unit restored to factory, md5
`7ac18ef2...`, uncalibrated. Details in STITCH_CALIBRATION.md 16.5.


---

## Decision: seam auto-measure withdrawn; /stitch/auto is diagnostics only (2026-08-19)

**Supersedes** "ship the seam auto-measure as a refusing instrument" (same date). That entry judged
the estimator honest because it refused on the hand-verified frames. Run at scale it does not: on
frame 1104, which carries a real 18 px ghost, the shipped module **published 33.0 px**, and across
7,688 frames it accepts control corridors (6.3%) almost as often as the seam (7.4%) - 1.18x against
its own `NULL_MARGIN` of 3.0 - with overlapping d distributions.

**Why it fails:** it measures a **step edge**, not a ghost. Two lobes fit a shirt-against-grass step
better than one, so `gain` is anti-correlated with truth on this material. Cross-frame agreement,
which was expected to be the discriminator, is *better at the controls* than at the seam, so it
cannot serve as the acceptance criterion either.

**The null shipped here was also defective:** `if ctl_ok and seam_rate < NULL_MARGIN * ctl_rate` is
skipped when the controls accept nothing, which is the common single-frame case - inert at exactly
the sample size the button uses.

**Decision:** keep the endpoint and the plumbing as **diagnostics**; remove the proposal.
`measure()` always returns `verdict="withdrawn"` with its numbers as evidence, and
`anchors_from_measurement` raises unconditionally so no result can become a curve. The UI has no
adopt control. The seam is calibrated by hand from the camera's installed state.

**Not attempted in this pass:** a fix. Colour gating was necessary and insufficient; discriminating a
ghost from a step is new work with its own acceptance bar, not a parameter tweak. Shards for
re-analysis: `F:/archive/duo3_stitch/harvest/report_shards_dense/`.


---

## Decision: one design system across Soccer-Cam and Team Tech Tools (2026-08-22)

**Context:** the web UI had four background colours (`#0a0b0f`, `#252525`, `#1c2536`, `#1b1b1b`),
two near-identical oranges (`#fb923c` accent vs `#f97316`), three font stacks, and a **light-mode
blue dashboard** linking straight into three dark amber pages. Root cause: every page carried its
own inline `<style>` block, so there was no mechanism by which consistency could hold.

**Rejected: keep amber as Soccer-Cam's accent, blue as TTT's.** The initial proposal was a family
where the accent hue distinguished the two products (amber = capture, blue = analysis). Withdrawn
because amber already reads as *warning*, and the palette proved it: `--accent: #fb923c` sat beside
`--signal-warn: #fbbf24`, so amber meant two things at once and therefore nothing.

**Decision:** Soccer-Cam ships TTT's dark theme **verbatim** — same colour, type, radius, spacing
and motion tokens. The products differ in register (TTT a workspace with light+dark; Soccer-Cam a
dark-locked appliance console), not palette.

**Colour now has three separate jobs**, which is the rule the system hangs on:

| Token | Means | Told apart by |
|---|---|---|
| `--color-accent` blue | interactive | — |
| `--color-record` red | capture in progress | motion — the only pulsing element |
| `--color-danger` red | failure | static, tinted bg, icon |
| `--color-warning` amber | a warning, and nothing else | — |

Record and danger share a hue deliberately (tally red is the broadcast convention) and separate by
motion and form, never by hue alone — also the accessible choice. This fixed a live bug on the TTT
side: `camera-manager` rendered `recording` as `status-badge--info`, making "this camera is
recording" the same blue as every link and focus ring.

**Mechanism, not just values:** one stylesheet at `video_grouper/web/static/soccer-cam.css`, served
by the orchestrator at `/static/` and by the annotation server at `/shared/` — one file, two
servers, never a copy. Pages are assembled from `video_grouper/web/chrome.py`.
`tests/web/test_design_system.py` (31 tests, ~4s) enforces it, because the previous state was
caused by nothing checking.

**Navigation** collapsed from four flat nav items to two destinations (Status, Settings) plus tasks
launched from context: `/setup/*` is entered automatically while config is incomplete, `/stitch`
from the cameras it acts on. Ordinal markers are now used only where order is real — the setup
wizard keeps its step tracker; the settings page lost `§ 01 … § 16`, which implied a procedure that
does not exist.

**Deliberately preserved:** the seam-calibration page still skips the webfont CDN (a phone at a
pitch should not wait on it) and now also inlines the stylesheet, so it issues no follow-up request
at all. Its condensed look rides the token fallback chain — do not trim those fallbacks.

**Exempt from tokens:** canvas stroke colours and categorical label swatches in the annotation
tools. Those are data-encoding and must stay mutually distinguishable.


---

## Decision: camera discovery cannot rely on ONVIF alone (2026-08-22)

**Finding:** Reolink ships with ONVIF **disabled**. Verified on the bench unit, a Reolink Duo 3
PoE at `192.168.86.24` — `GetNetPort` reports `"onvifEnable": 0`, and `GET /onvif/device_service`
returns 502. A WS-Discovery probe therefore finds nothing, on any interface. Confirmed it was not
an interface-selection problem by re-probing with `IP_MULTICAST_IF` bound to each of this machine's
five sweepable networks in turn: zero replies from all of them.

This matters because the setup wizard's "Scan for cameras" would have found nothing for most
Reolink owners while appearing to work.

**Decision:** discover by two methods at once and merge (`discovery.discover_cameras`):

1. **ONVIF WS-Discovery** — the only method that yields a model name without credentials, but only
   when the owner has turned ONVIF on. Kept for that reason.
2. **LAN sweep + unauthenticated fingerprint** — TCP-knock every host on the attached /24s, then
   ask whoever answers on port 80 what it is. Both vendors identify themselves in how they *reject*
   an unauthenticated request:
   - Reolink: `POST /cgi-bin/api.cgi?cmd=GetDevInfo&token=null` → 200 with `rspCode: -6`
     ("please login first")
   - Dahua: `GET /cgi-bin/magicBox.cgi?action=getSystemInfo` → 401 with a Digest challenge

   No credentials, no port-scanning of anything but port 80, and it works with ONVIF off.

**Sizing:** 256 concurrent connects at a 0.5s timeout. This machine has five sweepable networks
(~1270 addresses) because of WSL, Hyper-V and Tailscale adapters; the sweep completes in ~3.2s,
inside the ONVIF probe's own 3s, and the two run concurrently. Networks wider than /22 are refused
outright — a /16 is 65k hosts, which is not a scan.

**Also found:** the camera had moved from the `192.168.86.200` recorded in `config.ini` to
`192.168.86.24` via DHCP. A stale address in config is precisely what discovery is for; this is an
argument for offering a re-scan from Settings later, not only during onboarding.

**Not done:** no attempt at Reolink's or Dahua's proprietary UDP discovery broadcasts. The HTTP
fingerprint is vendor-documented behaviour.

## 2026-08-22: Versioned config migrations; one [TEAM.<key>] section per team

**Context:** Per-team settings were spread across six sections and the same team was spelled
differently in each. On the live install: `BU14 - Guzzetta` in `[TEAMSNAP.TEAM.0]`,
`Western New York Flash - 13B ECNL-RL Rochester` in `[PLAYMETRICS.TEAM.0]`, and `guzzetta` /
`13b ecnl-rl rochester` as `[YOUTUBE.PLAYLIST_MAP]` keys (configparser lowercases option keys). There
was no canonical team identity: TeamSnap matched on a section name, PlayMetrics on an option value,
and the playlist map on a *lowercased substring* — the last of which is the only reason the short
keys resolved at all. Two of the six per-team maps were dead code: `[BALL_TRACKING.PER_TEAM]` was
parsed then dropped, and `[PIPELINE.PER_TEAM]` round-tripped but `ordered_steps` ignored its team
argument *and* the team name it received was always `None`, because pipeline discovery read
`[MATCH] team_name` while match_info only ever writes `my_team_name`.

**Decision (a): a versioned migration framework**, `video_grouper/utils/config_migrations.py`.
`[SCHEMA] version` records the file's schema; every migration above that version is applied in order
and the result written back once, with the original kept as `config.ini.bak`. Absent version = 0.
A file from a *newer* build hard-fails rather than being silently mangled by an older one.

Mark's requirement was "solve this for this migration and future migrations… apply all the
migrations between version x and version y", and explicitly *not* permanent runtime shims. It runs at
startup, not in the installer: `installer.nsi` mentions `config.ini` only in a comment, auto-upgrade
returns early, the payload only lands in `$INSTDIR`, and NSIS is Windows-only while soccer-cam also
ships Docker/Linux. Startup is the only path all installs share. Comments are not preserved
(ConfigParser cannot); accepted, since `/config` already destroys them on every save.

The existing `[BALL_TRACKING]` → `[PIPELINE]` shim — which ran on *every load, forever* — became
migration v1, which both removes permanent code and proves the framework.

**Decision (b): `[TEAM.<key>]`** carries `name`, `aliases`, `enabled`, `teamsnap_team_id`,
`playmetrics_team_id`, `youtube_playlist` and `pipeline` (a per-team step-list override). One
resolver, `resolve_team`, replaces five matching rules: exact match wins across all teams, then
substring, longest identifier first. Migration v2 folds the old sections in and preserves the short
playlist-map keys as `aliases`, so spellings that worked before still resolve.

**Load-bearing detail:** migration v2 *deletes* the sections `TeamSnapService` and
`PlayMetricsService` build their `teams` lists from. `load_config` therefore projects `[TEAM.*]` back
into those lists. Without it an upgraded install would silently find no teams and both integrations
would quietly stop fetching schedules — verified byte-identical across migration on a copy of the
real server config.

**Decision (c): one default-config generator.** `create_default_config`, the setup wizard's
`_build_config` and `config.ini.dist` each hand-enumerated sections and all three disagreed (ARCHIVE,
AUTOCAM, PIPELINE, NODE, MOMENT_TAGGING each missing from a different one). They existed only because
nine `Config` sections were declared required with no `default_factory`, though eight construct with
no arguments — only `storage.path` genuinely needs a value. With defaults, a complete config is
`Config(storage=StorageConfig(path=...))` and a new section needs no generator edit, which is exactly
what a migration framework wants. `config.ini.dist` stays hand-written (its comments are the point)
and is guarded by a test that every `Config` section appears in it, minus a machine-owned allowlist
(`[SETUP]`, `[SCHEMA]`). That test found five undocumented sections, including `[AUTOCAM]` and its
licence key.

**Also removed, as dead config:** `PipelineConfig.per_team` and
`YouTubeConfig.playlist_map` (plus `YouTubePlaylistMapConfig`). Both are superseded by
`[TEAM.<key>]` and neither had a production consumer left. Leaving them would have been the exact
defect this change fixes — a config key that looks live and is silently ignored. `[PIPELINE.PER_TEAM]`
stays *reserved* in the parser so an unmigrated file's section is never mistaken for a step spec.

**Scope:** branched off `main`, independent of the unmerged watermark/archive work. Per-team
*archive* settings are deliberately excluded — `ArchiveConfig` does not exist on `main`. Whichever
merges second reconciles; the framework makes that a one-migration change.

**Files:** `video_grouper/utils/config_migrations.py`, `video_grouper/utils/config.py`,
`video_grouper/pipeline/config.py`, `video_grouper/task_processors/pipeline_processor.py`,
`video_grouper/task_processors/pipeline_discovery_processor.py`,
`video_grouper/task_processors/tasks/upload/youtube_upload_task.py`,
`video_grouper/web/setup/router.py`, `video_grouper/__main__.py`,
`video_grouper/service/main.py`, `video_grouper/config.ini.dist`,
`tests/test_config_migrations.py`, `tests/test_onboarding.py`,
`tests/web/test_config_editor.py`

## Decision: schedule sources are one interface with self-registering implementations (2026-11-27)

**Context.** `MatchInfoService` hard-wired TeamSnap, PlayMetrics and the TTT schedule: each returned a
differently shaped dict (`opponent_name` vs `opponent`, `location_name` vs `is_home`) and each needed
its own branch in four places, so adding the calendar feed (2026-11-26 decision) meant editing all
of them again. Mark: "clear, generic interfaces, so we can support various different implementations
without making a ton of changes throughout the entire app".

**Decided.** `video_grouper.schedule.IScheduleSource` (`find_game(start, end) -> ScheduledGame | None`,
`priority`, `authoritative`, `from_context`). Implementations live one per module in
`video_grouper/schedule/sources/` and register themselves with `@register_schedule_source`; the
package imports every module there. `build_schedule_sources(config, **services)` asks each
registered class for its instances; `MatchInfoService` takes the resulting list and never names a
provider. `ScheduledGame.to_match_info()` is the one place a game becomes `[MATCH]` fields.
**Adding a source is one new module**, plus a config field if it needs one.

Behaviour is unchanged: the TTT source is authoritative, TeamSnap (priority 10) beats PlayMetrics
(20), and each provider writes the same `[MATCH]` fields as before. Tests follow the same split:
`MatchInfoService` and the registry are tested only against the interface (fake sources); each
implementation has its own test module under `tests/schedule/`.

**Calendar feeds** are the first new source: `[TEAM.<key>] calendar_url` (Byga / Google Calendar
iCal). A club member's Byga feed mixes every group they belong to (Hilton Heat's, read 2026-11-27:
team events titled `<Type>: <team> (<location>)`, practices only during the indoor offseason); a
team's games are the events whose team label its `name`/`aliases` match. Game-title parsing
(`Game: <team> vs|@ <opponent>`) must be re-checked once Byga posts real games.

## Decision: hold only uploads over 15 minutes on an unverified YouTube channel (2026-11-27)

**Context.** #145 first held *every* upload while the channel's `longUploadsStatus` was not
`allowed`. The clip-request, clip and highlight-reel callers treat that as an ordinary failure, so
on an unverified channel parents' clips and reels were dropped, not held -- and they had uploaded
fine before. Mark asked for the boundary to be measured rather than assumed.

**Measured 2026-11-27** on a fresh, unverified channel (`eligible`), production upload path
(resumable `MediaFileUpload`, unlisted): 15 s, 30 s, 60 s, 2:00, 10:00, 14:30 and 15:30 all reached
`uploadStatus=processed` and were still present at +5 min (15:30 and 14:30 also at +38 min; the
short clips at +63 min). 20:00 and 60:00 were accepted (`200` + id, `uploaded`) and **gone within
15 s**. 2026-08-23 had 16:00 destroyed the same way. YouTube applies the limit after accepting the
upload and leaves nothing to read.

**Decided.** `upload_video` holds an upload only when it is longer than 15:00 (or its length can't
be read -- treated as long) and the channel isn't verified. Clips and reels upload normally. Long
uploads park and re-probe as before and resume once the owner verifies at youtube.com/verify. The
setup wizard still requires verification, because full games need it.
## Decision: soccer-cam reaches TTT only through ports; TTT stays optional (2026-11-27)

**Context.** `TTTApiClient` had grown to 79 public methods over ~69 TTT operations, used directly by
~16 modules, with four places constructing their own client. A review on 2026-11-27 (verified with
`grep -w` over `video_grouper/`, `training/`, `run.py`) found 31 methods that do nothing at runtime
(23 never called, 2 only internally, 6 reachable only from dead code), three calls to routes TTT never
built, and onboarding bugs: OAuth/magic-link sessions discard the refresh token; per-instance token
loading means a browser sign-in doesn't reach the running app; sign-in neither enables TTT nor
registers the device (`camera_id` is hand-typed); pipeline tasks persisted the TTT password into queue
state (fixed in #155). Mark: "TTT should be optional from soccer-cam. Soccer-cam should be able to
provide the info to TTT through a minimal interface", and "clear, generic interfaces, so we can
support various different implementations without making a ton of changes throughout the entire app".

**Decided.** Six ports beside the existing `IScheduleSource` — `IAccount`, `IDeviceLink`,
`IRecordingSink`, `IWorkSource`, `IEntitlements`, `IPhaseHintSource` — about 25 methods in all. Each
has a TTT implementation, a Null implementation (TTT off or not signed in) and a Fake for tests.
Implementations self-register as in `video_grouper/schedule/`; one composition point builds them and
owns the single shared TTT session; consumers receive ports and never construct a TTT client or read
`[TTT]` config. Dead client methods are deleted as each port replaces them. Plan and phase order:
`.claude/plans/ttt-integration-ports/PLAN.md`.

**Why ports, not a slimmer client.** TTT is one optional provider; the jobs (report recordings, take
remote work, check entitlements) are soccer-cam's. A port makes "TTT off" a real implementation with
tested behaviour instead of scattered `if client:` checks, and lets another provider plug in without
touching consumers.

**Guard.** `tests/contracts/test_ttt_api_contract.py` (#152) checks every remaining TTT call against
TTT's API, so the refactor can't silently break a route. Device sign-in (TTT-minted session over a
PKCE loopback flow, no Supabase in soccer-cam) is built separately and becomes `IAccount`'s TTT
implementation.

## Decision: devices register themselves with TTT through one idempotent route; dormant TTT features revived (2026-11-27)

**Context.** The phase-5 review (IDeviceLink) found: `[TTT] camera_id` is hand-typed and nothing writes
it, so recording reports silently do nothing without it; TTT's camera create route inserts on every
call (no dedupe; no serial on `CameraCreate`), machine/service upserts are select-then-insert, and
multi-team users land on an arbitrary team. It also found two features that existed only on paper:
the system-metrics heartbeat (read a nonexistent `config.ttt.service_id`, so it never ran) and
pulling stitch profiles saved in TTT's calibration tool down to the device (never wired).

**Decided (Mark).**
- A **new idempotent TTT route** registers this machine and its cameras (keyed on team + camera
  serial; unique index) plus the machine-camera link and returns the ids; soccer-cam calls it and
  fills camera ids itself. Chosen over chaining existing routes (duplicates on retry, name
  collisions on "default", no serial dedupe).
- **Revive the metrics heartbeat** (done: `DeviceHealth` over `heartbeat-enhanced`).
- **Build the stitch-profile pull.**
- **Fix TTT's device-link authorization now** (separate TTT PR): camera status / command routes ran
  with a service session and never checked that the caller manages the camera.

## Decision: cameras are identified by serial, managed by camera managers, and joined by possession (2026-11-27)

**Corrects the same-day entry above** ("a camera belongs to its person"). Mark: "The camera is
'managed' by a person in the camera manager role. Multiple camera managers might manage the same
camera, and might record multiple different teams." And on joining: "If someone has possession of
the camera, they should be able to upload to their teams."

**Decided.** A TTT camera has no single owner: its identity is its serial (unique), it is linked to
every team it records for, and it is managed by any camera manager / team admin of a linked team.
Device registration (`POST /api/internal/device-link/register`) upserts by serial and links the
caller's teams. Registering a serial that already exists **joins** it (the caller's teams are
linked; they can upload for their teams; other teams' recordings stay private to those teams).
Possession evidence: soccer-cam reports each camera's serial **and MAC address read from the camera
over the network**; once TTT has a MAC for a serial, a join must match it (a printed serial alone is
not enough). soccer-cam sends `mac_address` and logs any camera TTT refuses.

## Decision: connecting the camera is part of onboarding, and its step can be skipped (2026-11-28)

**Mark (2026-11-28):** "having the camera connected to the network and available should be part of
the normal onboarding process. It should be possible to skip the camera setup step."

- The setup wizard's camera step (`/setup/camera`) stays the normal path: scan the network, confirm
  the make with the camera's credentials, save. Before this, Next and Save both required an address,
  so a person without the camera to hand could not finish setup at all.
- **Skip — add a camera later** (`POST /setup/camera/skip`) finishes setup with no camera. On a
  re-run it leaves the configured cameras exactly as they are: skip means "no change", never
  "remove".
- A camera is added later from the dashboard's existing **Add a camera** link, which re-enters the
  wizard at the camera step. A fresh wizard state on a finished install now starts from the
  configured storage path. Before this, that link's flow bounced the person back to the start at
  Summary and could have written the storage step's default over the real path. The link opens
  the step in add mode (`/setup/camera?add=1`): a pre-filled name that a configured camera already
  carries becomes a free one (`camera2`, ...), because saving upserts by name and the link also
  shows when every camera is disabled or the service reports none. Re-running setup from the start
  still updates the camera of the same name.
- An install with no camera starts cleanly. `job_capabilities` read `config.camera` (the first
  camera) and raised `IndexError` at startup when TTT job polling was on; it now announces no camera.
  Verified by starting the real app with zero cameras and TTT jobs on: no errors.
- A configured camera is expected to be reachable between games, which is why onboarding connects
  it. It is unreachable while it is out at a game. During those hours the camera poller logs
  "unable to connect" at INFO, not as an error, and the device link backs off after a failed probe
  (5 min, doubling to 1 h; #160).

## Decision: a stuck download can be skipped from TTT; skip commands are addressed to one install (2026-11-28)

A download that keeps failing holds its camera's watermark, and with it the archiving of every
later game, until a person gives up on it. The local dashboard could already skip one (#161); a
camera manager away from the install could not.

- **Same decision, same function.** TTT queues a camera command `skip_download` (`parameters`:
  `machine_id`, `group_dir`, `file_name`, `reason`, `requested_by`). The `CommandExecutor` runs the
  dashboard's own `directory_state.skip_download`, recorded as `TTT: <requested_by>`, and completes
  the command with `success`, a message a person can read (the refusal, when it is refused), and
  whether anything changed. No second code path decides what may be skipped.
- **Installs report their stuck list.** Each device-link tick reads `list_stuck_downloads` and
  sends it through `IDeviceLink.report_stuck_downloads` (TTT: `PUT
  /api/internal/device-link/stuck-downloads`, which replaces this machine's whole list; `[]` clears
  it) when the list changed, and at least hourly regardless, so TTT can tell a current list from an
  install gone quiet. Only when the link has an account (the camera-registration gate): a TTT-off
  install reads and sends nothing. Entries go out under the camera's TTT id; one whose camera TTT
  doesn't know is left out, and new camera ids trigger a resend.
- **Skip commands are addressed by `machine_id`.** Several installs can share one TTT camera (it
  is identified by serial and joined by possession, entry above), and a camera command is polled
  by every install that has that camera. A file in `2026.07.01-10.00.00` on one install means
  nothing on another. So a command whose `parameters` carry a `machine_id` that isn't this install's
  is neither acknowledged nor run here: it stays pending for its install. Commands without a
  `machine_id` behave as before.

## Decision: a group whose every file was skipped settles as `skipped` (2026-11-28)

**Context.** The 2026-11-27 skip decision lets a person give up on a download that keeps failing.
The rest of the group combines without that file. But when every file in a group was skipped,
`is_ready_for_combining()` is False (nothing to combine), so the group never left the download
phase. It no longer held the camera watermark, since skipped files are settled. Nothing settled
the group itself, though: the StateAuditor looked at it on every pass, `list_stuck_downloads` kept
reading it, and the dashboard showed it as `pending` indefinitely.

**Decided.**
- **New settled group status `skipped`** (`SKIPPED_GROUP_STATUS`), added to
  `SETTLED_GROUP_STATUSES`. It means exactly "this group has files and a person skipped every one
  of them": nothing to combine, trim, upload or archive.
- **Not `not_a_game`.** That status records a person's or the duration check's verdict that the
  recording was no match. An all-skipped group may well have been a real game whose footage was
  lost. Reusing `not_a_game` would misreport that on the dashboard and in any later sync.
- **Set in both places a group can end up all-skipped.** `skip_download` sets it in the same
  locked write as the last skip. The StateAuditor sets it for a group already in that state on
  disk (skipped before this change). `DirectoryState` saves keep an on-disk `skipped` group over a
  stale in-memory download-phase status, the same rule as a skipped file entry.
- **Derived, so reversible by data, not by a person.** If a file that is not skipped joins the
  group later (the poller appending a segment within the 5 s gap), the auditor puts the group
  back to `pending` and the normal download/combine flow resumes. No files are skipped or
  un-skipped by this, and nothing is deleted. A skipped group stays on local disk, because the
  archive step only takes `complete` groups.
- **Where it is honoured:** the auditor stops queuing downloads (settled set) and never queues a
  combine (`is_ready_for_combining` is False). The watermark already passed its files. The
  dashboard's game list shows the raw status, `skipped`, next to the file count, like
  `not_a_game` and `archived`. The stuck-downloads list leaves settled groups out. Reprocess does
  not roll `skipped` back, because it is not one of its terminal statuses.

**Files:** `video_grouper/models/directory_state.py`, `video_grouper/task_processors/state_auditor.py`,
`tests/test_skip_download.py`, `tests/test_state_auditor_enhanced.py`.

---

## Decision: remote commands this application does not handle are refused by name, never acknowledged as done (2026-11-28)

**Context.** `CommandExecutor` (remote commands over the device link) listed five commands as
supported. One, `skip_download`, was implemented. The other four (`restart`, `start_recording`,
`stop_recording`, `delete_old_files`) logged a line and returned `{"success": true}` with a message
such as "Recording started", so the sender was told a camera had been restarted or files deleted
when nothing had happened.

**Decided.**
- **`success` is true only when the command did what it names.** The four placeholders are removed.
- **These four are not this application's job.** Camera control (restart, start/stop recording)
  and on-camera file deletion are sent from the camera manager's phone straight to the camera's own
  API on the local network, and the server is to stop queueing them for soccer-cam. This is the end
  state, not a placeholder for a later implementation here.
- **The four names stay recognised** (`NOT_SUPPORTED_COMMANDS`) and are answered
  `{"success": false, "message": "<name> is not handled by this application"}`, so a server that
  still queues one gets a clear refusal. The other option was to drop them and let them fall into
  "Unknown command: <name>", which would read as a typo on the sender's side.
- **`SUPPORTED_COMMANDS` is exactly what runs** (`skip_download`). A name moves there only with the
  code that carries it out; a name listed there with no code behind it still returns a failure.
- **Nothing else changes on the wire.** The result goes to the device link unchanged
  (`DeviceLinkProcessor._run_command` -> `complete_command`), after the usual acknowledge.
- **Known gap, not changed here:** `TTTDeviceLink.complete_command` logs and swallows a failed
  PATCH. The command was already acknowledged, so the server no longer offers it, and its result is
  lost. Fixing it needs results kept locally and resent until accepted, which is its own change.

**Files:** `video_grouper/api_integrations/command_executor.py`, `tests/test_command_executor.py`,
`tests/test_device_link_processor.py`.

---

## Decision: moment clips are cut for finished games, from the broadcast when it is ready (2026-11-28)

**Context.** `ClipDiscoveryProcessor` cut tags only for groups whose status was `trimmed` or
`uploaded`. Nothing sets `uploaded`, and `ready_broadcast_for` only offers the broadcast for
finished statuses, so clips were cut only while a group was exactly `trimmed`, always from the
full-field `<slug>-raw.mp4`, and a tag that arrived after the game moved past `trimmed` (the usual
case: people tag after the game) never became a clip. A failed tag-offset write was also ignored
and the clip created anyway; the tag stayed pending upstream and would be cut again.

**Decided.** The group's status decides; a tag is cut once, from the file it will keep:
- **No settled trimmed video** (`pending`, `downloaded`, `combined`, `combine_failed`,
  `trim_failed`, `not_a_game`, `skipped`, none): tags left alone, no API calls. A re-trim puts a
  group back to `combined`, so its tags wait for the new timeline.
- **`trimmed`, `pipeline_queued_reprocess`:** when this install renders a broadcast
  (`post_trim_processing_active()`), wait for it, because a clip cut now would stay full-field for
  good. Otherwise the trimmed video is final: cut from it.
- **`ball_tracking_complete`, `pipeline_complete`:** cut from the finished, current broadcast
  (`ready_broadcast_for`), else the trimmed full-field video.
- **`pipeline_failed`, `pipeline_cancelled`:** cut from the trimmed full-field video. A broadcast
  left by a failed or cancelled render may be partial and is not used. *Owner's choice, default
  shipped:* these could instead wait for a reprocess; they are cut now so the tags are not held
  indefinitely for a reprocess that may never be asked for.
- **`complete`, `archived`:** as `pipeline_complete`, limited by `[ARCHIVE] after_upload`, because
  a clip is written into the game folder (`clips/`) and the archive step copies that folder file by
  file and, for `move` / `discard`, deletes exactly the files it listed after marking the group
  `archived`:
  - `keep` (default): cut.
  - `copy`: wait while `complete` (the copy is coming), cut once `archived` (local files stay).
  - `move` / `discard`: never cut. A clip written now would be left in a folder being removed, or
    cut from a file being deleted.
  - Any setting: an `archived` group whose trimmed video is gone is skipped silently.
- **`archived` counts as a finished render** in `recording_locator._RENDER_DONE_STATUSES`. It is
  reached only from `complete`; without it, reels, clip requests and moment clips for an archived
  game kept on disk (`copy`) would fall back from the broadcast to the full-field file.
- **API calls are bounded.** Finished games stay on disk by default, so each is asked for pending
  tags when first seen, when its `state.json` changes, and otherwise every
  `settled_recheck_seconds` (15 minutes). *Owner's choice, default shipped:* the interval.
- **The offset write comes first.** It is what takes a tag off the pending list, so a failed write
  means no clip and a retry next poll. Tags that cannot be placed (outside the recording, before
  the trim start) are judged once per `state.json` version.
- **Known gap.** If the offset write succeeds and `create_clip` then fails, the tag is no longer
  pending and never gets a clip. It is logged as an error; recovering it needs server support
  (listing tags that have an offset but no clip).

**Files:** `video_grouper/task_processors/clip_discovery_processor.py`,
`video_grouper/task_processors/recording_locator.py`, `tests/test_clip_discovery_processor.py`.

## Open question: seam correction is too slow at 8K for a whole game (2026-11-29)

**Not decided; for the owner.** `stitch_correct` decodes every frame, shifts the right half, and
re-encodes the whole panorama with the source's codec, which is libx265 for the Reolink's 7680×2160
HEVC (`video_grouper/pipeline/steps/stitch_correct.py`). Measured on a real 78 s recording from the
camera (7680×2160 HEVC, 20 fps, 20 Mbps, AAC 16 kHz):

- Per 10 frames, decode took 2.6 s and RGB conversion plus the seam shift 2.0 s (about 0.46 s per
  frame together). That is slow, but not the bottleneck.
- On a **loaded** PC (other heavy jobs running), the libx265 encode ran at **0.09–0.26 fps** as
  reported by x265 itself, with its 16-thread pool (4 frame threads, WPP): 35–111 s of wall clock per
  10 frames across three runs.
- On the **same PC with nothing else heavy running**, the whole step ran a 3 s cut of the same
  recording (72 frames) in 149 s; x265 reported **0.49 fps** (72 frames in 147 s).
- So 78 s of footage (1576 frames) takes about 1 hour quiet and 2–5 hours loaded. A 90-minute game
  (~108,000 frames) takes **about 61 hours** even at 0.49 fps. The step is first in the `homegrown`
  preset, so it blocks everything after it. Since 2026-11-29 it also runs by default whenever the
  install has a saved stitch profile.

**Audio checked on a real recording (2026-11-29, `main` at ec37297).** The 3 s stream-copy cut went
through `stitch_correct` and then a two-variant `frame_fanout` render. Probed afterwards, every
output keeps the source's frames, duration and audio track (#186), and all 49 audio packets in each
output are byte-identical to the source's:

```
clip3s.mp4          | video hevc 7680x2160 frames=72 dur=3.619s | audio aac 16000Hz ch=1 dur=3.136s
clip3s.stitched.mp4 | video hevc 7680x2160 frames=72 dur=3.621s | audio aac 16000Hz ch=1 dur=3.136s
render_a.mp4        | video h264 1920x1080 frames=72 dur=3.621s | audio aac 16000Hz ch=1 dur=3.136s
render_b.mp4        | video h264 1920x1080 frames=72 dur=3.621s | audio aac 16000Hz ch=1 dur=3.136s
```

Options, not yet weighed:

- [ ] A hardware encoder (NVENC / Quick Sync / AMF HEVC) where one is present.
- [ ] A faster libx265 preset (`ultrafast` / `superfast`) with a quality check, since
      `_output_stream_spec` keeps the source bitrate.
- [ ] Correct only what later steps need: apply the shift per frame inside detection and render
      (`stitch_remap.apply_shift_to_frame_rgb`) instead of writing a corrected copy, so the only
      encode is the render's own 1080p output.

## Findings to resolve (2026-11-29)

Recorded while fixing the related defects. Unchecked items are still open.

- [ ] `ReolinkCamera.apply_optimal_settings` has **no production caller**. Only tests reach it;
      `grep -rn apply_optimal_settings video_grouper/` finds only the three definitions. Its `gop`
      value and refusal reporting were fixed in #187, and its bitrate choice in #193.
- [ ] **`apply_optimal_settings` changes network and recording settings in the same call as the
      encoder, with no way to apply only one part.** One call sets the recording schedule
      (`SetRecV20`, 24/7), NTP and the timezone (`SetNtp`, `SetTime`), US DST, switches DHCP to a
      static IP (`SetLocalLink`), and rewrites the ISP and image settings, as well as `SetEnc`.
      That made it unsafe to run on a live camera just to check the encoder. *Open question for the
      owner:* split it so each part (recording, time, network, encoder, image) can be applied and
      checked alone, before wiring it into onboarding.
- [x] **Checked on the camera (2026-11-29, Duo 3 on custom firmware, encoder settings only,
      approved by the owner).** Each `SetEnc` sent the camera's own current `Enc` with one
      `mainStream` field changed, and was read back with `GetEnc`:

      | Sent | Raw reply | Read back |
      |---|---|---|
      | `gop=3` | `[{"cmd": "SetEnc", "code": 1, "error": {"detail": "set config failed", "rspCode": -13}}]` | unchanged |
      | `bitRate=12288` | `[{"cmd": "SetEnc", "code": 1, "error": {"detail": "param error", "rspCode": -4}}]` | unchanged |
      | `bitRate=10240` | `[{"cmd": "SetEnc", "code": 0, "value": {"rspCode": 200}}]` | 10240, gop 2 |
      | baseline, `bitRate=20480` | `[{"cmd": "SetEnc", "code": 0, "value": {"rspCode": 200}}]` | full `Enc` identical to the saved baseline |

      - **A refusal is `code: 1` with `error.rspCode` and `error.detail`.** So the code before #187
        did mark it failed, just with no reason; `reolink_rejection` now reports both. An
        out-of-range `gop` gives -13 "set config failed"; an unlisted `bitRate` gives -4 "param
        error". Neither changes anything.
      - `GetEnc` with `action=1` lists the limits in `range.Enc[0].mainStream`: `gop {min 1, max 2}`
        (seconds); `bitRate [3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 20480]`; `frameRate
        [20, 18, 16, 15, 12, 10, 8, 6, 4]`; and `default {bitRate 10240, frameRate 20, gop 2}`.
      - The bitrate list depends on the firmware. On **stock firmware** it ends at 12288. On
        **custom firmware** (this camera) it ends at 20480 and has no 12288. So the old "raise to
        12288" would have been refused with -4 and lost the whole `SetEnc` on custom firmware.
        Fixed in #193: the method uses the largest listed bitrate, which lets it use whatever
        the firmware offers.
      - Not run: `apply_optimal_settings()` as a whole, for the reason in the item above.
- [ ] `ProcessingConfig.seam_realign_enabled` and `seam_realign_profile_path`
      (`video_grouper/utils/config.py`) are **read nowhere** in `video_grouper/`. Seam correction
      is configured by `stitch_correct.stitch_profile_path` or the saved profile (#188). Remove
      the fields through a config migration, or give them a meaning.

## Decision: a command report that does not get through is kept and sent again, never dropped (2026-11-29)

**Context.** `TTTDeviceLink.acknowledge_command` and `complete_command` caught every failure, logged
a warning and returned nothing, so the caller could not tell. A command was run even when its
acknowledgement failed. A result whose PATCH failed was lost: the command had already been
acknowledged, so the server stopped offering it, and the person who sent it never learned the
outcome. This was recorded as a known gap on 2026-11-28 ("remote commands this application does
not handle are refused by name"). A command whose executor raised was not reported at all.

**Decided.**
- **The port says whether a report got through.** `acknowledge_command` and `complete_command`
  return a `CommandReport`: `"delivered"`, `"retry"` (it did not get through now) or `"refused"`
  (the other end will never take it). They still never raise. The TTT link maps an HTTP 400, 404,
  409, 410 or 422 to `"refused"`, and every other failure (no answer, 5xx, 401, 429) to `"retry"`.
- **A command runs only once its acknowledgement is delivered.** On `"retry"` the server still
  holds it as pending and offers it again on a later heartbeat, so it runs once, not twice.
- **An undelivered result is kept and sent again.** On `"retry"` it is written to
  `<storage>/device_link_unsent_results.json`, so a restart does not lose it. It is sent again on
  every tick whose heartbeat succeeds, until the other end takes it, refuses it (logged as an
  error), or it is 7 days old (`UNSENT_RESULT_MAX_AGE`; given up and logged as an error). The
  command itself is never re-run to get a result.
- **A command that raises is reported as failed** (`"<type> failed: <error>"`), not left
  acknowledged with no result.

**Known gap.** If an acknowledgement reaches the server but its reply is lost, this install treats
it as `"retry"` and does not run the command, while the server no longer offers it. That needs the
server to re-offer acknowledged commands with no result, which is its own change.

**Files:** `video_grouper/integrations/device_link/{base,fake}.py`,
`video_grouper/integrations/device_link/sources/{ttt,null}.py`,
`video_grouper/task_processors/device_link_processor.py`, `tests/test_device_link_processor.py`,
`tests/integrations/device_link/test_ttt_device_link.py`,
`tests/integrations/device_link/test_null_device_link.py`.

## Decision: every Reolink login is paired with a logout; firmware is detected, not assumed (2026-11-29)

**Context.** Setup is to configure the camera through its API right after it is selected, applying
everything it can, and that differs between stock and custom firmware. Two prerequisites were
missing:
- **Sessions leaked.** Nothing in `video_grouper` sent `Logout`. Each setup "Test" (`probe_reolink`,
  `ReolinkCamera.check_availability`), each tray pause/resume, and each service restart left a
  session open. Per the custom-firmware work, the camera allows five sessions and holds an
  abandoned one for its lease (an hour), so a few clicks could lock setup out of the camera.
- **The firmware could not be told apart.** Every build reports the same stock version string.

**Decided.**
- **Logout everywhere a session is opened and not kept.** `ReolinkCamera.close()` logs out the
  session it holds; setup's camera test and the tray call it. The `discovery.py` helpers
  (`probe_reolink`, `configure_always_record`, `change_password`) log out in a `finally`. A failed
  logout is not an error.
- **A rejected token is replaced once.** `_api_call` logs in again and retries once on rspCode -6
  ("please login first": logged out, or the camera rebooted). Before, the instance kept sending the
  dead token until its lease ran out.
- **Firmware detection** (`ReolinkCamera.detect_firmware`, `ReolinkFirmware`):
  - First, `GET /downloadfile/soccercam/build.txt` with no login. Custom firmware serves its build
    manifest there (`key=value` lines: `variant=`, `pak=`, `netstate=`, ...) and stock answers 404.
  - Without a manifest, the main-stream bitrate list from `GetEnc`: it ends at 20480 on custom
    firmware and 12288 on stock firmware.
  - Otherwise "unknown".
  - `manages_recording` is true for custom firmware with a `netstate=` line. Its daemon switches
    recording on at the field and off at home, so setup must not set the recording schedule there.
- **No password in the debug HTTP logs.** With `LOG_LEVEL=debug`, `_log_http_call` wrote every
  request body to `<storage>/camera_http_logs/`, so `Login` and `ModifyUser` put the camera
  password on disk in plain text. Password fields are now replaced with `***`. Files written before
  this change may still hold it: delete `<storage>/camera_http_logs/` (they are debug output only).

**Not verified on a camera.** The manifest path and the -6 retry were not exercised against the
camera for this change. The bitrate lists and the refusal shapes are the ones recorded on
2026-11-29.

**Files:** `video_grouper/cameras/reolink.py`, `video_grouper/cameras/discovery.py`,
`video_grouper/web/setup/router.py`, `video_grouper/tray/main.py`, `tests/test_reolink_camera.py`,
`tests/test_camera_discovery.py`, `tests/web/test_setup_wizard.py`.

## Decision: setup configures the camera through its own API, one group at a time (2026-11-29)

**Context.** The owner's direction: setup configures the camera through its API right after it is
selected, applying everything it can configure, using the camera's own API functions.
`apply_optimal_settings` did all of it in one call, with no way to apply or report one part. It
also had no caller, set the timezone an hour off for half the year, and hard-coded US
daylight-saving rules.

**Decided.** `video_grouper/cameras/reolink_setup.py` has one function per group. Each reads the
current values, writes only what differs, reads them back, and returns a `GroupResult`: applied /
already set / would apply / skipped / refused (the camera's rspCode and detail) / not applied
(read-back differs) / needs owner / unreachable. `apply=False` makes the same decisions without
writing, for setup's confirmation screen. `configure_reolink()` runs them in order, in one login,
logged out at the end. One group failing does not stop the next.

- **Encoder** (`GetEnc`/`SetEnc`): the camera's own maxima from its range reply. That is the
  highest listed bitrate (12288 on stock firmware, 20480 on custom firmware), the highest frame
  rate, the longest keyframe interval (`gop` max, 2 s), and High profile when listed. The rest of
  `Enc` is sent back as read.
  - On custom firmware it is never changed while the camera records, because a change restarts
    the stream; it is skipped with a reason.
  - On custom firmware the result also says that a later build may encode above the reported rate.
- **Recording** (`GetRecV20`/`SetRecV20`): always on. `enable` 1, the timed row all 168 hours, and
  `overwrite` 1, so a full card does not stop recording. Only the timed row is written; motion and
  detection rows stay as they were. The result's summary is the read-back schedule ("Records N of
  168 hours a week"), so a stock-firmware owner can see whether it took. **Skipped on custom
  firmware whose daemon switches recording** (`netstate=`). Not recording at home is expected there
  and is not a fault.
- **Time** (`GetNtp`/`SetNtp`, `GetTime`/`SetTime`): the camera's own NTP (pool.ntp.org, unless
  the owner set a server). `timeZone` is the **standard** offset. The DST rule is this computer's
  own zone, read from its transitions, because the API takes only numbers: month, week of month
  with 5 = the last, weekday with 0 = Sunday, and hour. The same fix is applied to the old
  `apply_optimal_settings`.
- **Image** (`GetIsp`/`SetIsp`, `GetImage`/`SetImage`): the outdoor-field profile
  (`OUTDOOR_ISP`/`OUTDOOR_IMAGE`). On by default, shown, and can be skipped in setup.
- **Network** (`GetLocalLink`/`SetLocalLink`): the camera's current address, made fixed. The
  camera only ever joins the home network, and at the field it is on no network at all.
  - The values written are the camera's own, as `GetLocalLink` reports them.
  - It writes only when the reported address is the one setup is talking to and the gateway is on
    that subnet; otherwise it is "needs owner" and nothing is written.
  - On this camera, read on 2026-11-29 while on DHCP, the `static` block held the live lease.
  - DNS stays what the camera reports (the router), else the gateway.
  - The owner is told to reserve the address in the router, with the camera's MAC.
  - After the write, setup waits up to 60 s for the camera to answer. A lost reply is judged by the
    read-back. A camera that does not come back is reported "unreachable" with recovery steps.
- **The tray's Pause/Resume Recording** goes through `set_recording()`. It is refused, with the
  reason, when the custom firmware switches recording, and logs out afterwards.

**Not exercised on a camera.** No group has written to a camera yet. Always-on recording on stock
firmware in particular has **not been run on a stock-firmware camera**. The only camera to hand
runs custom firmware, so the stock path is built from the API facts and tested with fixtures
taken from that camera's own replies (`GetRecV20`'s stock initial values: enabled, the timed row
all off, motion and detection rows on). It will be checked for real the next time a camera is on
stock firmware, or by a first outside user. The read-back summary is there for that.

**How recording works, by firmware.** Stock firmware: setup turns on always-on recording (enabled,
the full timed schedule), and the camera then records whenever it has power, whatever the network.
Custom firmware: the camera itself records whenever it is not on the home network and does not
record at home; setup leaves recording alone. The supported sequence at a game is: power off,
carry to the field, set up, power on, and it records. As a plain caution, setup does not turn off
the camera's own traffic to its gateway (time sync, DNS, cloud access) on custom firmware: that
traffic is what its home detection sees.

**Files:** `video_grouper/cameras/reolink_setup.py`, `video_grouper/cameras/reolink.py` (time
fixes), `video_grouper/tray/main.py`, `tests/test_reolink_setup.py`, `tests/test_camera_config.py`.

## Decision: the setup wizard configures a Reolink camera right after it is picked (2026-11-29)

**Context.** The owner's direction: configure the camera through its API right after it is
selected, applying everything it can configure, and keep the screen simple. The engine is
`reolink_setup` (decision of the same date above).

**Decided.**
- **A new step, `/setup/camera/configure`, between Camera and Team Tech Tools, for Reolink only.**
  Dahua goes straight on, as before.
  - `GET` reads the camera (`configure_reolink(apply=False)`, which writes nothing) and shows one
    card per group: what it will set, or that it is already set, left alone, needs the owner, or
    got no answer.
  - The network card shows the address, mask, gateway and DNS to be fixed, and tells the owner to
    reserve that address in the router.
  - The picture profile has one tick box, on by default. Nothing else is optional.
  - `POST` (Apply) runs the groups and shows what the camera reports for each.
  - **Try again** re-reads the camera first; **Skip** and **Continue** go on to the next step.
  - The outcome is listed on the summary page.
- **Setup remembers the camera** by the serial it reports (`GetDevInfo`) and the MAC from
  `GetLocalLink`, both written to `[CAMERA.<name>]` (`serial`, new `mac`). When the camera being set
  up matches a configured one by either, setup says "This is your camera ..." and updates that
  camera (new address, same name) instead of adding another. That covers a rescan after an address
  change, or "Add a camera" for one already configured.
- **Results stay open-ended.** A group the page does not know is still shown, under its own name.

**Not exercised on a camera.** The page was checked in the browser at desktop and phone widths from
the preview harness (`setup-camera-settings*.html`). Running it against a real camera waits for the
on-camera check, which needs the owner's approval.

**Files:** `video_grouper/web/setup/router.py`, `video_grouper/web/setup/state.py`,
`video_grouper/utils/config.py` (`CameraConfig.mac`), `video_grouper/cameras/reolink_setup.py`
(network summary wording), `video_grouper/web/preview.py`, `docs/GETTING_STARTED.md`,
`tests/web/test_setup_wizard.py`.

## Checked on the camera: setup's camera configuration on custom firmware (2026-11-29)

Not a new decision: the results of running `reolink_setup` (the two setup decisions above) against
the owner's Reolink Duo 3 on custom firmware build 4931 (`netstate=v3`). The camera was at home and
not recording. The run used `main` at 31b03ee, with the owner's approval. Every session was logged
out.

**Reads (nothing written).**
- `detect_firmware`: custom, from the build manifest; `manages_recording` true.
- Encoder, idle at home: `bitRate` 20480, `frameRate` 20, `gop` 2, High. That is already the camera's
  maximum, so the encoder group is "already set" and writes nothing. This build encodes at a higher
  rate by itself while it records. The setup summary says so rather than "correcting" the reported
  20480.
- Recording at home: `enable` 0, timed row 168/168, `overwrite` 1: the daemon's own state.
- Network plan: keep the current address fixed. The guards passed (the `static` block equals the live
  lease). **Not run.**

**Applied** (the owner chose to keep the result; the baseline is kept for reference):

| Group | Result | Read back |
|---|---|---|
| encoder | already set | unchanged |
| recording | skipped (custom firmware switches it) | `GetRecV20` unchanged: the daemon's state was left alone |
| time | applied | `timeZone` 28800 → 18000; `Dst.enable` 0 → 1; end rule October/last → November/first (US); NTP was already on |
| image | applied | `backLight` Off → DynamicRangeControl, `drc` 128 → 150, `dayNight` Auto → Color; saturation/contrast/bright/sharpen 128 → 150/140/118/145 |

A full re-read of every group, compared with the baseline, shows exactly those fields and nothing
else. `GetEnc`, `GetRecV20`, `GetNtp` and `GetLocalLink` were unchanged; the clock's own ticking
fields were ignored in the comparison.

**Setup corrected a camera whose clock had been three hours off.** Before the run it was set to
UTC−8 with daylight saving off, and read 14:57 when local (US Eastern) time was 17:57. After the run
it reads local time to within seconds. This matters because soccer-cam matches recording times to
games.
- **Not caused by flashing:** a flash keeps the camera's settings, including the time zone and the
  encoder (`reolink-duo3-tweaks`).
- **Since at least 2026-08-22:** the offset between each recording's local-time file name and its
  UTC file timestamp shows the camera on UTC−8 from then on. The likely cause is the recovery after
  the camera was unresponsive in mid-August; this is not confirmed. Setup does not need re-running
  after a normal flash; a configuration reset or recovery does not keep the time zone.

**Finding for the owner.** Recordings made between that change and 2026-11-29 are named three hours
behind Eastern standard time (four hours during daylight saving). Anything that matched them to
games by file name in that window may be off. No matching code was changed for this.

**Still not exercised on a camera:** always-on recording on stock firmware, and the network group.

## Decision: soccer-cam finds the camera again when its address changes, by serial (2026-11-30)

**Context.** A real owner plugs the camera into the home router (through its PoE injector), and the
router gives it an address by DHCP. The router may give it a different address after a power cycle
or when the lease changes. soccer-cam reached the camera only by the address stored in
`[CAMERA.<name>] device_ip`. `ReolinkCamera` and `DahuaCamera` use `self.device_ip` for every API
call and download, and discovery ran only in the setup wizard. So a moved camera was "not
available" on every poll until setup was run again. Setup's habit of fixing the address (since
2026-04, "so it doesn't change on reboot") worked around this at a cost. A fixed address inside the
router's range collides with another device unless the owner reserves it, and owners do not. The
camera also cannot be reached on any other network, and on custom firmware without a network shell
the only undo is reaching the camera to switch it back.

**Decided.** `video_grouper/cameras/relocate.py`, driven by `CameraPoller`:
- **When:** a camera has missed 3 polls in a row. The wait between searches is 10, 20, 40, then
  60 minutes while nothing is found, so a camera simply switched off between games is not swept
  for every few minutes all week.
- **How:**
  1. Sweep the directly attached networks with the existing setup scan, no login. The sweep covers
     the /24 around each of this computer's own addresses, so a large subnet is never swept whole.
  2. Narrow before any login. With a known MAC, this computer's neighbour (ARP) table says which
     swept address has it, and only that address is logged into. If no address has it, nothing
     is logged into. Without a MAC (older installs), or when the neighbour table cannot be read at
     all, at most 3 cameras are tried, those reporting the same make first. Later searches rotate
     to the rest.
  3. Log in with the stored login, read the serial, and log out. Logins go over the camera's HTTP
     API, the same transport every other call to the camera uses. Addresses tried are logged; the
     login never is.
  4. The camera whose serial matches is this camera. Any other is logged out of and left alone.
- **No serial, no search:** it never guesses.
- **On a match:** the shared camera object (used by polling and downloads) moves to the new
  address at once, its old API session dropped. The address is written to `config.ini`; the
  service's config watch then restarts it, so every part uses the new address. `save_config`
  now writes to `config.ini.tmp` and moves it into place, so no reader sees a partial file.
  Windows refuses to replace a file another handle has open; after a few short retries it writes
  in place, as it did before. The restart now waits for an upload in progress as well as a
  download (`_has_active_transfer`).
- **What answers at the address must be this camera.** At start and after every outage the poller
  reads the device's serial (`check_identity`). If it is another camera's (for example two cameras
  swapped addresses), nothing is synced from it; it counts as this camera not answering, which
  leads to the search by serial. A device that gives no serial is not refused; it is asked again
  within the hour.
- **A stored `:port` is kept** when the address moves.
- **Identity:** the serial and MAC come from `[CAMERA.<name>]` (written by setup since #199) or,
  for a camera set up earlier, from `<storage>/camera_identity.json`. That file is in the storage
  folder beside soccer-cam's other state, holds only names, serials and MACs (no login), and is
  written atomically. The poller fills it the first time it reaches the camera, so an existing
  install learns them without a restart.
  - A camera that gives no serial is asked again hourly, not every poll.
  - A device whose MAC contradicts the one setup recorded is refused, not recorded as this camera.
  - Failing to save the file never stops polling or downloads.
  - **Known limit:** for an install set up before setup recorded the serial, the identity is
    learned from whatever answers at the stored address on first contact. A camera replaced under
    the same name keeps the old learned identity until its section is rewritten by setup (which
    stores the serial, and that wins).
- **Checked on the camera (2026-11-30, read-only):** a test config storing a wrong address
  (192.168.86.99) found the camera at 192.168.86.22 in about 5 s. It sent one login, to that one
  address only (MAC match), and wrote the address back. No camera setting was changed.

**Files:** `video_grouper/cameras/relocate.py`, `video_grouper/task_processors/camera_poller.py`,
`video_grouper/video_grouper_app.py`, `video_grouper/utils/config.py`,
`tests/test_camera_relocate.py`.

## Decision: setup leaves the camera's address as the router gives it; a fixed address is an opt-in (2026-11-30)

**Supersedes** the network part of "setup configures the camera through its own API, one group at
a time" (2026-11-29), which made the current address fixed by default.

**Context.** A real owner plugs the camera into the home router through its PoE injector, and it
takes an address by DHCP. A fixed address set by setup has costs. Unless the owner also reserves it
in the router, which owners do not, the router can give it to another device. The camera then
cannot be reached on any other network. On custom firmware without a network shell, the only way
back is to reach the camera and switch it to DHCP. The reason for fixing it, keeping soccer-cam
able to reach the camera, is now met by finding the camera again by serial when its address changes
(decision of 2026-11-30 above).

**Decided.**
- **The network group no longer runs unless the owner ticks "Keep this address fixed
  (advanced)".** It is off by default, with the reservation and the other-networks costs explained
  beside it.
- **Unticked, nothing about the address is written, but it is still read** so the results say what
  the camera has. Where setup would have fixed the address, the results say "The camera keeps the
  address your router gives it. If the router gives it a new one, soccer-cam finds the camera
  again by itself." An address that is already fixed, one that needs the owner, or a camera that
  did not answer is reported as such.
- **Apply is offered whenever the camera answered,** so a camera that is already set up still gets
  its per-group read-back.
- **Docs:** `docs/GETTING_STARTED.md` and `docs/HARDWARE_SETUP.md` now say to leave the camera on
  DHCP.

**Files:** `video_grouper/web/setup/router.py`, `video_grouper/web/preview.py`,
`docs/GETTING_STARTED.md`, `docs/HARDWARE_SETUP.md`, `tests/web/test_setup_wizard.py`.

## Checked on the camera: the setup wizard end to end, as a real owner's camera is plugged in (2026-11-30)

Not a new decision: the results of running the setup wizard from `main` (02ebd86) against the
owner's Reolink Duo 3 PoE, as it is plugged in at home (DHCP, 192.168.86.22; custom firmware build
4932). The owner approved the run. A throwaway config and storage folder were used, deleted
afterwards. The camera login was never typed into the browser by the run's tooling. No camera
setting was written.

- **Camera step:** **Scan for cameras** found the camera (192.168.86.22, Reolink) with no login,
  and picking it filled the form.
- **Camera settings plan:** Video quality *Already set* (20480 kbps, 20 fps, keyframe 2 s, High).
  Recording *Left as is* (custom firmware manages it). Clock *Already set* (UTC-5 standard, US
  daylight saving, NTP). Picture *Already set*. Network address *Optional*, unticked, showing
  192.168.86.22 / 255.255.255.0 / gateway and DNS 192.168.86.1 and the camera's MAC. No pending
  write.
- **Apply:** every group read back as already set or left as is. The network group was read but
  not written.
- **Summary and save:** the saved `config.ini` held the camera with `serial = <the camera's serial>` and
  `mac = ec:71:db:00:00:01`.
- **Re-run:** "Add a camera" (suggested name `camera2`), then the same camera. The settings step
  said "This is your camera default; setup updates it rather than adding another."
- **Afterwards:** the camera was still on DHCP at the same address, and no wizard session was
  left open (`GetOnline` showed only the checking session).
- **Found and fixed (#211):** with the picture already set, the plan offers no tick box, so Apply
  left the picture group out of its results. It is now always read back and shown.

**The network group (keep the address fixed) was not applied on this camera.** It has never run on
real hardware. The custom-firmware work gave these conditions for it on this camera:
- A fixed address makes the camera unreachable on a router with a different address range.
- On build 4932, which has no network shell, the only undo is switching it back to DHCP through
  the camera's own settings.
- The hardware reset should not be relied on for this unit.

The owner chose to leave the camera on DHCP, which is now setup's default (#210). Soccer-cam
finds the camera again by serial when its address changes (#209). That was checked read-only on
this camera from a wrong stored address; a real DHCP address change has not been observed yet.

**Docs** (`GETTING_STARTED.md`, `HARDWARE_SETUP.md`, `TROUBLESHOOTING.md`) now describe 1.0.0
for a non-technical owner:
- Plug the camera into the home router, run setup, and pick the camera it finds.
- There are no router or static-address steps. The camera is found again by itself within about
  an hour if its address changes.
- It records at the field with or without a network.
- The installer asks nothing about the camera; setup opens in the browser.
- Dahua / EmpireTech owners get the camera found, checked and saved by setup, and set recording
  and quality in the camera's own page; setup does not change their camera's settings yet.

## Decision: ball detectors consume source frames and return source-pixel candidates (2026-11-30)

**Context.** A temporal heatmap and a tiled RGB box detector need different inputs at
the ONNX boundary. Both can describe the ball to selection using the existing
`candidates/2` row.

**Decided.** Construct one detector per recording from the loaded session, source
dimensions, field polygon and inference settings. Choose the adapter by the tensor
signature: a three- or four-plane input with a single-channel heatmap, or an RGB
input with post-NMS six-column boxes. Feed every decoded BGR frame in order with
its source index and timestamp. Each call returns a list of centre x, centre y,
confidence and apparent diameter in source pixels (null for unknown size).
Only sampled indices are serialized, including empty samples. Each adapter owns
its preprocessing, tiling and history. Results are synchronous and close releases
per-recording state.

Selection uses the configured or embedded learned selector when available. With
no selector, rank in-field candidates above a confidence floor, giving a small
bonus near the previous pick. A missed sample breaks continuity and interpolation.

## Decision: downloaded models are cached by sha256 (2026-12-03)

**What.** Model files the pipeline downloads go to `<storage>/model_cache/`, named by their
sha256, with the two most recently used versions per model kept
(`video_grouper/ball_tracking/model_cache.py`). This covers a licensed model's encrypted
artifact and any openly published model pinned by sha256 (`fetch_public_model`). Which model
`detect` uses is unchanged.

**Why.**
- A licensed model used to be downloaded on every run (45–100 MB). The cache keeps the
  **encrypted** artifact only, and only after it has decrypted, so nothing plaintext of a
  licensed model reaches disk; a licence is still requested each run.
- Every read re-hashes the file (a corrupt one is a miss and is downloaded again and replaced
  atomically); writes are temp-file + rename. A manifest with no `artifact_sha256` is never
  cached, and a download that doesn't match its sha256 is a hard failure.
- A refused artifact download (401/403, e.g. an expired short-lived link) says to run again to
  re-acquire the licence.

**Rejected.** Caching decrypted plaintext (defeats the in-memory-only rule); an unpinned
"latest" public URL (an unverified download would be loaded).

## Decision: field_detect defaults to the openly published field model (2026-12-03)

**What.** `field_detect` now picks its model: `model_path` (always wins) → `model_key` (a
licensed model, only when set explicitly) → the **public field model**, the release asset
`field-outline-v3.0.0/field_outline_v3.onnx`, pinned by sha256 in `field_detect.py` and loaded
through the model cache's pinned public-model download (`fetch_public_model`; cache group
`public-field`). Before this, an unconfigured install always asked for a licence for the field
model, so it failed without a signed-in account.

**Why.**
- The field model is the project's own network trained on human-set field polygons (see the
  field-outline v3 entries), so it is published under the repository's licence, GPL-3.0, with no
  account or key. It keeps the previous version's input and output, so `field_detect` needs no
  other change.
- An explicit `model_key` stays a hard licensed path: a licensing failure stops the step rather
  than silently switching to a different model.
- Setting `public_model_url` empty turns the public model off; the step then requires
  `model_path` or `model_key`.

**Rejected.** Keeping the licence request as the default (blocks installs without an account
for a model anyone may download); an unpinned "latest" URL (an unverified file would be loaded).

## Decision: only app releases are "Latest"; the update check skips model releases (2026-12-03)

**What.** Model releases in this repository (`field-outline-vX.Y.Z`, `ball-detection-vX.Y.Z`, …)
are published with `gh release create … --latest=false` (or `gh release edit … --latest=false`).
The app release job (`build-windows-service.yml`) sets `make_latest: true`, so a `vX.Y.Z` app
release is always the one marked Latest. The update check (`video_grouper/update/update_manager.py`)
no longer assumes `releases/latest` is an app release: if its tag is not `vX.Y.Z`, it lists the
releases and takes the newest published, non-prerelease `vX.Y.Z` release, then applies the usual
version and required-asset checks. A non-app tag is logged at debug level, not as an error.

**Why.** Publishing `field-outline-v3.0.0` made it the repository's Latest release. The update
check parsed `field-outline-v3.0.0` as a version, logged an error on every check, and could not see
app updates until an app release was marked Latest again.

**Rejected.** Moving model releases to another repository (the release URL is pinned in code and
already published); relying on the publish flag alone (one forgotten flag would break update checks
again).

## Decision: 0.5.x (VideoGrouper) installs move to 1.0.0 by hand (2026-12-03)

**What.** The 1.0.0 installer does not migrate a 0.5.x install, and no release attaches an
installer under the old name `VideoGrouperSetup.exe`. Users of 0.5.x follow the manual steps in
`docs/GETTING_STARTED.md` ("Upgrading from 0.5.x"): turn off automatic updates, uninstall
VideoGrouper keeping its data, install Soccer-Cam, then copy `config.ini` across or run setup
again.

**Why.** From 1.0.0 the service, install folder, registry key, data folder and tray task are
named Soccer-Cam instead of VideoGrouper. 0.5.x checks `releases/latest`, needs an asset named
`VideoGrouperSetup.exe` and installs it silently (`auto_update` defaults to true). A 1.0.0
installer under that name would install alongside the old one: the old service would stay
registered and start at boot, both would serve port 8765 and poll the camera, and the old one
would download and run the installer again on every check. Few installs run 0.5.x, so a
documented manual move is enough.

**Rejected.** Attaching the 1.0.0 installer under the old name (the duplicate install and
reinstall loop above); migration code in the 1.0.0 installer (not worth it for the installs
affected).

## Decision: the seam math ships in the package; camera shell access is an opt-in add-on (2026-12-03)

The `/stitch` page used to load its toolkit by path from `reolink-duo3-tweaks/vpe/`,
and the installer and Docker image carried those files, including `stitch_apply.py` and
`camsh.py`, which drive the custom firmware's root shell.

- The math (`lut2d`, `seam_metric`, `seam_vertical`, `seam_echo`, `seam_layers`,
  `stitch_solver`) is now `video_grouper.stitch`, imported normally. Snapshots and the
  stitch scalars use the stock HTTP API (`video_grouper.stitch.camera_api`).
- Reading or writing the live mesh and pulling the pre-blend layers stay with the
  firmware (`stitch_apply.py`, the new `seam_capture.py`, `camsh.py`). They are no
  longer bundled, and are loaded only when `SOCCERCAM_CAMERA_ADDON` names a firmware
  checkout. Without it the page measures, proposes and saves a profile, and says how
  to enable applying.

**Why:** the app's installer is to be code-signed, and a signed app should not carry
tools that open a root shell on a camera. Owners running the custom firmware already
have its checkout. This is also the first step of moving the firmware tree to its own
repository.

## Decision: save recording publication before archive (2026-12-02)

YouTube can finish before Team Tech Tools accepts the recording report. Save
the report outside the working recording folder so the archive can reclaim
footage after local persistence. Use the original registration's endpoint,
team and recording ID for retries. Keep both video IDs and each view's timing
in the report, including when YouTube uploading is later turned off.

Team Tech Tools stores both views for a registered recording even when it
cannot choose a game. A valid response with either match outcome settles the
retry. Camera managers can choose the game in Team Tech Tools.

## Decision: select a managed recording team in setup (2026-12-02)

For a Soccer Cam installation, use the chosen recording team for both schedule
lookup and new recordings. A signed-in camera manager with one team can use
that team automatically. When more than one team is available, ask the operator
to choose. If access to the saved team is removed, the operator can change it
in Settings. Late files and reports keep the recorded destination of their
group.

## Decision: keep the full capture for schedule-only processing (2026-12-02)

Schedule entries identify candidate games. The packet-derived recording spans
confirm the footage overlaps a game and exclude gaps and skipped material.
Require one eligible game when NTFY is disabled. Keep the full capture because
the schedule provides no operator-confirmed trim points. Before the first
upload, resolve the stored Team Tech Tools team and camera recording.

## Decision: a TTT restart request completes at the new upload, on the install that holds the footage (2026-12-05)

**What.** A restart request (TTT "Restart from here") is the job of the install that downloaded the
recording; another install never claims or fails it. It is `running` from when it is applied
until the re-run reaches a new upload, then `completed` with outcome `uploaded` or
`upload_blocked` (counted as completed; the request line says YouTube blocked it). A recording with
no install on record is adopted by the first install that has its footage. A Download restart
fetches only the missing camera files and waits, without failing, while the camera is
unreachable; it fails only when the camera answers and no longer has the files, or a download
fails after it answered. Decisions by Mark, 2026-12-05.

**Why.** Completing at "applied" said Done before anything was re-run, and was refused by TTT's
lifecycle anyway (the request stuck at claimed). A team-wide queue let an install without the
footage take and fail the owner's request. Cameras are usually offline (at the field, or off), so
an unreachable camera is the normal state, not an error.

**Rejected.** Treating `upload_blocked` as failed (the upload exists; its playability is the
recording's Upload step); failing a Download restart on an unreachable camera; re-applying a
restart each time it is listed (a receipt in the folder applies it once per request).

## Decision: a highlight reel left rendering resumes on its install, or TTT hands it back (2026-12-05)

**What.** A reel claimed for rendering is a 20-minute lease held by this install, extended by
every progress report (per clip, during the upload). After a crash, restart, sleep or power loss
this install resumes its own unfinished reels: its poll asks for them (`include_claimed`), TTT
gives a reel back to the install holding the claim, and a render receipt
(`<storage>/highlights/receipts/<reel id>.json`, for the same clips) skips what already happened:
an upload TTT never heard about is reported, not repeated; a cut still on disk is uploaded, not cut
again. If nothing reports for 20 minutes, TTT puts the reel back to pending for this install, and
fails it on the second lapse in a row ("Rendering stopped on <PC> and didn't finish. Retry when
that computer is on."); the camera manager or the family can Retry it. A reel that already has a
video (a re-render) keeps it instead: back to ready, saying the new version stopped on that PC. Decided by Mark,
2026-12-05.

**Why.** The claim moved a reel to `generating` and only a report from the same run moved it on;
a run that died never sent one, so the reel showed "Rendering" forever, and a re-claim got 409 and
was skipped. The receipt keeps a resumed run from uploading a second copy of the same reel; it
records the upload as soon as YouTube assigns the id, since the uploader then waits minutes for
YouTube's processing check before returning.

**Old reel cuts (2026-12-05).**
Each reel's cut now has its own folder (`highlights/<reel id>/`) instead of one file per title,
so nothing bounded them. When Team Tech Tools acknowledges a reel's result, its receipt is marked
`acknowledged_at` instead of deleted, and a later render never reuses it. At startup, after the
saved queue loads, the reel processor deletes each cut folder and its receipt acknowledged more
than `[STORAGE] highlight_cut_retention_days` ago (default 30), and orphans: an unfinished
receipt, or a cut folder with no receipt, older than that, for no reel in the queue. A reel in
the queue is never touched, and every deletion is logged. A receipt holding an upload Team Tech Tools
hasn't recorded is never deleted: it is what stops the reel being uploaded again. Only folders
directly inside `highlights/` named by a reel id are touched, and a receipt that can't be read is
kept and reported (2026-12-06: a stray `.json` receipt named `highlights/` itself). Why: disk stays bounded; recent cuts are
on hand if YouTube processing fails or someone wants the file; an older cut can be made again
from the footage. Rejected: deleting the cut as soon as the result is acknowledged; keeping every
cut.

**No second upload, no upload without the claim (2026-12-06).** The resumable upload session is
saved in the receipt once YouTube opens it and before any byte is sent, because the client opens
the session and sends the first chunk in one call and a reel fits in one chunk: a stop after
YouTube took the video would otherwise leave nothing to find it by. A later run asks YouTube about
that session and never starts another upload while its state is unknown. Every report carries the
claim's token, and the run uploads only after Team Tech Tools accepted a progress report right
before; a refused report, a failed check or a failed lookup stops it. A rejected upload drops the
receipt. A reel whose result never got through is listed again every minute until settled.
Rejected: searching the channel's uploads for the reel (an upload can take minutes to appear in
the listing, and the search costs quota); uploading after a failed lookup (the old behaviour).

**One upload per render, found again by its tag (2026-12-06, later the same day).** A saved session
can't settle every case: it expires, its answer can be lost, a receipt can be corrupt, and after a
lapse another install renders the reel with no receipt at all. A 404 on an expired session doesn't
prove YouTube never took the last bytes. So every upload carries a tag naming its reel and render,
and before any new upload the channel's uploads playlist is read (`playlistItems.list` and
`videos.list`, two quota units per 50 uploads) for that tag; a video found there is used, unless
YouTube rejected it or it is the version a re-render replaces. The receipt is keyed by the render
(clips, offsets, each source's content, renderer version), not by the sources' names or times, so
renaming or touching a source no longer hides an accepted upload, while a source corrected in place
makes another render; a rejection is recorded in the receipt rather than relying on deleting it.
Tags, not the description: a description is public. Never deleted: duplicates are used or logged,
never removed from YouTube. What remains: a video takes a moment to appear in the uploads playlist,
so a run that lost the answer and finds nothing waits about two minutes, looking again, before
uploading; a stop in the seconds between YouTube taking a video and it appearing there, followed by
a restart after the session expired and the wait, could still upload twice. Rejected: searching
with `search.list` (100 units a call, slower to index); deleting duplicates (never done
automatically).

**Bounds that hold on a slow line, a big channel and a flaky network (2026-12-06).** The
uploads scan stops at its floor (a day before the reel was created: no upload of it, by any
install, is older) or at the playlist's end; a scan that fails on the way (an error, quota) is
"unknown" and nothing is uploaded until a later try. Earlier it stopped at a small page cap and took
a miss for "absent". One search reads at most 1,000 pages across its scans (2,000 quota units, a
fifth of the default daily quota), so it always finishes within a day's quota. Each scan starts
again from the newest upload and gets an equal share: a single scan reads up to 50,000 uploads, a
patient search (four scans) up to 12,500 each. An earlier upload deeper than that is not found:
the search logs a warning and uploads (an accepted window, below). A processing check that got no
answer at all is "unknown"
for a reel, never "present" (which could publish a video YouTube rejected); a game keeps it as
uploaded, as before, since re-uploading a whole game is the worse mistake. An upload interrupted
once its session is open is "unknown" too and its session is probed later: the bytes may have
arrived. The lease can't run out under a slow chunk: each trim, the join and each chunk start only
after TTT took a report from the claim (a chunk report is tried three times), a heartbeat renews the
lease every minute while a chunk is in flight, and chunks are sized from the measured rate
(256 KiB multiples, up to 8 MiB) to take about 2 minutes, a tenth of the 20-minute lease. The size
is fixed when a session opens and kept with it in the receipt (a resume sends the same size): the
resumable protocol expects every chunk but the last to be one size, so the rate measured on one
session sizes the next. A refusal
stops the work at its next step, and ten minutes without a confirmation stops it to resume later.
The channel an attempt went to is kept in the receipt, and signed in to another one the reel is
not uploaded (its earlier upload could only be found on the first channel). While it handles reels,
an install lists work at least every 15 minutes: TTT lapses a dead render only when its reel is
read, and nothing else would make anyone read it. What remains: a chunk taking five times longer
than the one before it, at the moment the network to TTT also fails, could still outlast the lease;
and an install that takes over a reel after a lapse can't see an upload the first install made to
a different channel.

**Every request fenced; one render per request; a second channel made visible (2026-12-06).**
Right before each request on an upload session (every chunk, the first one included, a chunk sent
again, and the status query on a saved session), TTT must take a report from the claim. The stop
is checked again once the report is accepted, so a refusal, ten minutes without a confirmation, or
a cancelled run seen while the report was out still stops the request. The session's transport
never re-sends a request on its own: the OAuth token is refreshed before the fence when it is near
expiry, and a 401 is an unknown outcome (the session is probed later) instead of google-auth's
refresh-and-resend, which would go out beneath the fence. httplib2's own reconnect retry (it sends
a request again after a failed or malformed answer) and its redirects are off for the session's
PUTs: such a failure is an unknown outcome too. A live `308` that asks to wait is waited
out (over 30 s, the upload stops and resumes no sooner), and one claiming the whole file is
unknown, not continued. A cancelled run waits up to five minutes for its upload thread, and no run
uploads the reel while that thread is alive. The render id also names the video a re-render replaces, so each
render request has its own tag: a third render of identical clips never settles with the first
render's video. A request keeps the files it was first cut from (a broadcast video finishing in
between doesn't make its resume another render), and a saved upload is reported straight away only
if the sources haven't changed since; otherwise the tag search finds it. If a source is gone by
the resume, the reel is cut from another (another render, another tag): the receipt names the
request (it carries over until TTT takes a result, as TTT's record of the request's attempts does)
and what it cuts without the source bytes, and before a new upload the sessions of the request's
other cuts of the same clips are asked how they ended and their tags are searched too. TTT lists
earlier claims of the request that reached the upload, and a takeover searches the channel
patiently like an attempt with no outcome. A receipt drops only earlier entries TTT has taken: an id
or a session TTT never took may be the only record of an upload, and is kept, however many renders
follow. Rejected ids aren't bounded, a corrupt receipt naming an upload is never deleted, a reel
with a receipt moved aside as unreadable keeps its cut, and a receipt recording an earlier render's
upload keeps its cut. Out of YouTube quota (at any step, the channel lookup included), a reel waits
for the quota to reset (midnight Pacific) and is never failed for it; an outcome that stays unknown
is tried less and less often (up to hourly). In smoke-test mode nothing asks YouTube anything. **A takeover on another channel is an accepted duplicate
path, but never a silent one:** the install sends the channel with its upload reports, TTT records
both uploads' channels against the reel, and the reel's owner is told it may be on two channels.
Neither video is ever deleted.

**What can still upload a reel twice.** YouTube's insert has no idempotency key, so a duplicate
can't be ruled out, only narrowed to these windows, each documented and none silent to the code:
1. A request already sending its last chunk when the claim is lost: the fence stops every later
   request, but one in flight can't be recalled, and a cancelled run's thread that outlives the
   five-minute wait finishes its request. A takeover meanwhile could upload too.
2. A takeover on the same channel whose earlier upload isn't in the uploads playlist after four
   scans over about two minutes (the takeover searches, then uploads).
3. A takeover on another channel: it can't search the first channel, so it uploads; TTT records
   both channels and tells the reel's owner (nothing is deleted).
4. An earlier upload deeper in the channel's uploads playlist than the search reads: 12,500
   uploads for a patient search (four scans), 50,000 for a single scan. Past that the search
   logs a warning and uploads. Accepted: it keeps every search within a day's quota.

**Rejected.** Failing on the first lapse (a sleeping laptop is common; it resumes when it wakes);
a server-side timer (no cron: TTT lapses a reel the next time anyone reads it); deleting a
lapsed reel's earlier uploads (never auto-deleted).
