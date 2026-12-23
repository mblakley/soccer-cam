# Single-pass Hare CPU film

This opt-in experiment makes a 1920×1080 soccer film from a fixed panoramic
recording. It does not replace the installed service pipeline. Use a fresh
output directory for each input. The command refuses to reuse a directory.

## Run

Run from the repository root in the project Python environment. Use the
matching v8 seed 1 directory with `manifest.json` and `hare.onnx`, Detector B,
the public field outline model, and the bundled person model. The command
checks the model digests in `film_cpu.WEIGHTS`.

```powershell
python -m training.experiments.hare.film_cpu $source $outputDirectory `
    --hare-dir $hareDirectory --detector-b $detectorB --field-model $fieldModel `
    --require-clean
```

For the independent player-only comparison, use the same source, field model
and person model. The player-only command enables the wide guide, skips both
ball models and records the variant as `players_only`.

```powershell
python -m training.experiments.hare.film_cpu $source $outputDirectory `
    --field-model $fieldModel --players-only --require-clean
```

In this mode the decoder still releases every native picture for stabilization
and rendering. BGR conversion applies only to the union of the startup field
samples and every `--person-step` frame. Missing ball observations are by
design. Score the camera against independent source marks. A tracker accuracy
or recovery statistic would be meaningless here.

Pass `--source-sha256` to pin a known input. No score labels, event boundaries,
previous camera commands, or cached detections are inputs. Use native landscape
panoramas. Rotation and missing, duplicate or out-of-order decoded timestamps
are errors. The first audio stream must support MP4 passthrough.

Use `--require-clean` for measured film and training runs. Choose a fresh
directory outside the checkout. The flag checks the entire worktree before
the run and again before publication. An outstanding change or an intervening
commit fails the check. The film receipt or training manifest records the Git
revision, effective arguments, Python and package versions. Keep it with the
private source, evaluation clock, labels, weights and scoring scripts.
Keep the original observations and commands. Films through `a339cf29` used
wall-clock allowances, so the same revision alone cannot reconstruct those
search decisions. The current scheduler depends only on the ordered requests
and their source times. Compare the search modes, candidate coordinates,
camera commands and presentation timestamps separately from runtime and
encoder metadata when checking a second machine.

## What the command measures

* It stages the original in `input.mp4`, reads packet timestamps without
  decoding, and verifies the input digest. Source transfer is timed separately.
  A separate network staging operation should be reported separately too.
* A single native decoder feeds field calibration, stabilization, tracking
  and the final warp. Twelve frames across the first 56 frames supply field
  keypoints. These same frames continue down the pipeline. Moving cameras or
  sustained obstructions during startup can invalidate that calibration.
* Stabilization works from native luma where available. A short delay supplies
  the right half of its symmetric smoothing filter. At end of input, the
  emitted corrections are checked against smoothing the whole measurement
  history. The final renderer uses those same corrections.
* Hare sees each available native step with a two-frame lookahead. Detector B
  runs on recovery requests. The `source_time_calls/1` policy gives each film
  one full and one local search at the start. A second full search becomes
  available at 9 s, then one more every 28 s. A second local search becomes
  available at 1 s, then one more every 4 s. Unused calls accumulate. The
  minimum gap is 6 s for full searches and 12 s when a nearby location is
  available. Local searches use up to two tiles at least 0.45 s apart.
  At 90 minutes these allowances permit up to 194 full and 1,351 local
  searches. Each request records its source time in microseconds, whether
  there was a nearby location and the chosen mode. Detector runtimes measure
  cost only. Slower machines do the same work for the same requests.
* Every fourth native frame supplies a camera observation slot. A missing
  ball stays missing. Player detections default to every 40 frames. The
  camera uses the nearest available player set by presentation time. Those
  proxy rows never confirm a ball or an actor identity.
* With `--play-guide`, a fixed 66-degree view follows groups of moving players.
  It uses the real player samples and discounts persistent spectators.
  When the group is away from midfield it allows up to 11 degrees of extra
  space toward that end. A supported moving ball can pull the view back.
  It smooths the aim over three seconds
  on each side within the available window. A per-recording table reuses pitch
  bounds for the fixed lens, with direct measurement near uncertain edges.
  The original tracking, backward search and Detector B budgets still run.
  The camera can keep play in view even when the track has no ball claim.
  `moving_ball_updates` counts eligible steering observations on the committed
  grid. It is neither a count of confirmed balls nor a measure of actual pans.
* The camera commits 80 frames with 100 frames of lookahead and up to 60 s
  of previous observation context. Each solve fixes the preceding four
  unrounded samples in all three axes and checks motion limits at joins.
  Whole-game planning and rolling planning can produce different views.
  Frame indices are native. The planner uses average FPS while stabilization,
  recovery budgets and output timestamps use the original time base.
* Uncommitted pictures and queued output share a limit of 182 frames at the
  default settings. The stabilization lookahead, decoder buffers, 59-frame
  BGR history and final warp futures are additional. Plan for substantial
  RAM on 8K input. No full-resolution intermediate movie is written.

## Review

`render.mp4` is the encoded film. Check for a **completed** `cpu-receipt.json`
with the output hash before accepting it. A partial file can be present during
encoding or after an exception. `rolling-progress.json` reports frames
committed to the output queue, which can lead the encoder.

The receipt records source and model identity, stage times, worker totals,
decode and mux counts, and measurement budgets. Worker times overlap. Use
the measured elapsed processing time for throughput and report
`1.5 * processing_seconds / source_seconds` as hours per 90 minutes.

`hare-track-evidence.json` keeps forward and repaired positions separate.
`camera_path.json` contains the committed commands. `clip-framer-track.json`
and `rolling-diagnostics.json` describe the rolling decisions.
`hare-person-framer-input.json` contains the final observation set and
`player-provenance.json` identifies each nearest player sample. Historical
windows could only use evidence available at their own cutoff.

Verify a movie independently against the source timestamps and marked
source-visible ball centers. Review encoded pixels for errors at the edges
and on camera transitions. Distinguish framing during retrieval or an injury
pause from a measured game-ball identity during play. A search, absence, or
stationary ball alone does not establish a stoppage or a legal restart.
The command does not officiate restarts or apply a calibrated lens stitch.

Use `--hold-exterior` to withhold a persistent motion-corrected position
at least eight local ball diameters outside the polygon. This rule requires
at least four consistent observations spanning half a second. The tracker
can still search or correct its position. The published track and camera
omit the suspect coordinates. The evidence file preserves withheld rows
separately. Count them as abstentions when scoring identity.

Use `--limit-camera-holds` to age a camera recovery hint from the last
credible departure. A new proposal can otherwise extend the old camera
target backward across an unobserved gap. At four interpolation horizons
(currently 12 seconds), release the old target to player framing. The
change cannot accept the rejected proposal or add a ball detection.
Each window logs the expired hints that fall in its committed frames.

## Review a candidate efficiently

1. Start with short, labelled plays and the earlier regressions. Use the
   same frame identities, observation horizon and search budget per arm.
   Cache only identical requests, including the source, frame, model,
   ordered tile origins and any crop or stabilization transform. Replaying
   detections is suitable for a camera change. Run the new detector for a
   model change. Fan out from one native source decoder for a paired run.
2. Check the resulting views, initially with the renderer's projection.
   Compare how often the game ball stays in view by game and seed, the
   longest sampled losses, gross offsets, abstentions, pan reversals,
   zoom changes, extra searches and CPU cost. Watch the worst transitions.
   A better result on only one seed or one play is weak evidence.
3. Advance a promising candidate to fresh 5–10 minute passages, then a
   half, then a complete unseen game. Include ordinary periods alongside
   known challenges. Review the actual encoded pictures and audio,
   source clock and real processing time. Record transfer separately.
   Do not treat a cached replay as a timing test.
4. Diagnose misses before collecting examples. Keep one representative
   per incident plus distinct phases if the failure changes. Inspect the
   unmarked panorama and adjacent frames. If a correct target was available,
   check the camera. With no position, check the search, budget, continuity
   and last known view. If a recognizer chose an impostor, review paired
   positive and negative crops. A visible ball outside the searched tiles
   does not establish a recognition failure.
5. Mine only eligible training games. Use independent human marks for the
   actual game ball. A mixed crop keeps its positive. A physical spare ball
   needs a separate identity decision. An ambiguous view stays unlabelled.
   For every distractor, find the corresponding human target by game, segment,
   segment frame and global frame. Score the stored positive window separately,
   even if the negative window is empty. Inspect the surrounding frames when
   either answer is questionable. Defer disputed pairs together without changing
   the source label or treating model agreement as truth. Check both locations
   through the actual training loader before accepting a focused view.
   Protect held games and adjacent frames, deduplicate runs of near-identical
   images, and keep everyday play in each training mix. Revisit selected
   crop windows within the original sampling weight using `train --selection`.
   Restore the hard examples to a new training round when the same error
   recurs across games with adequate matched positives.
6. A sealed test used to design a fix becomes a diagnostic. Keep a different
   unseen match for the next final decision. Never move held-game images
   into a training manifest while retaining the same evaluation claim.

After independent source scoring, create a compact incident ledger without
decoding video. Use a fresh output file.

```powershell
python -m training.experiments.hare.film_review viewer-outcomes.json film-review.json
```

An input film report has a `summary` containing source and output SHA-256
digests and a `samples` list. Each visible row has frame, presentation time,
human source center, signed rendered edge margin, in-frame flag, forward and
final claims with angular errors. The tool also accepts a paired comparison
with a source digest and `results[arm].samples`. Replay results have no film
digest. Keep these reports separate from training selections.

The default cadence is a check every ten frames within 0.65 seconds. Adjust
`--step` and `--gap-s` only to match the original review design. A gap,
unmarked ball, obscured view or half boundary ends an incident. The report
keeps elapsed time between observed misses separate from time until the next
in-frame check. An isolated miss has unknown loss duration. Gross positions
at least 10° away trigger review even when the ball stays visible. Check the
actual camera motion before calling one a wrong-object move.
