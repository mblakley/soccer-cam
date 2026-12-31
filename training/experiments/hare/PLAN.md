# Hare: training plan (2026-12-19)

"Tortoise and hare": detector B (slow, reliable) searches the field; the **hare** is a cheap model that follows the
ball on every frame in a small crop around where it should be. When the hare loses it, B looks back to where the ball
was and forward to where it will be, and the hare fills the gap from both ends. Goal: ball in frame. Target cost on an
integrated GPU: under 40 ms a frame (crop decode/cut included).

## Task
Input: a short stack of crops centred near the predicted position, frames on both sides of frame t.
Output: ball heatmap at t (plus sub-pixel offset and size) and an explicit "no ball in this crop".

## Data
- Positions: B's saved rows (the `ds_v1` index, and B half runs). B labels only the sampled frames; the model needs
  pixels of neighbouring frames, not labels on them.
- Positives: B row with score >= 0.5 that is not a static spot. Negatives: crops with no B row >= 0.2 nearby, static
  spots (spare balls, heads, cones) and crops around people.
- The ball is placed anywhere in the crop (position jitter), and many crops hold no ball, so "the middle" is no answer.
- Excluded from training: the gate games and same-venue games (`tile_gate/common.py: NOT_FOR_TRAINING`), and the
  games used for evaluation below.
- Evaluation, never trained on: human ball labels of Fairport 05.28, Western NY Flash 05.30, Upper 90 05.10,
  Irondequoit 06.04. Gate games stay for the final, separate check.

## Stage one: short clips with frequent labels (Mark, 2026-12-19)
A "dense clip" is 8 or more human ball labels in one segment with gaps of 8 frames or less.

| Use | Game | Clips | Labels | Frames |
|---|---|---|---|---|
| train | Irondequoit 06.15 | 12 | 219 | 1560 |
| train | Fairport 06.06 | 6 | 107 | 808 |
| train | Chili 05.27 | 3 | 31 | 212 |
| test (held out) | Lakefront 06.07 home | 3 | 55 | 384 |
| test (held out) | Fairport 05.28 labels | | 62 | |
| final check only | Spencerport 05.31 (gate) | 39 | 924 | 4989 |

- Every frame of a clip is a sample: between two human labels at most 8 frames apart the position is interpolated
  (training only; scoring uses the human labels themselves).
- Extra training positions: B rows on every frame of the training clips, used only where they agree with the labels.
- Store wide crops (512 source px, frames t-4..t+4) once, so crop size, frame count and channels vary without a
  rebuild. Small data: a first model should train in minutes, and it must first prove it can fit its training clips.

### Stage one code (2026-12-19; not yet run for real, cold review first)
- `build_clips.py` builds the crop dataset from the human labels (spec JSON: games with role train/test), decoding the
  raw segment clips with the game's display rotation, one frame at a time; `train.py` trains the heatmap model
  (about 286k parameters at the baseline inputs; `--overfit` checks it can fit its training crops); `score.py` scores
  the held-out labels with the crop at a seeded random offset. Tests: `tests/test_hare.py`.
- Chili 05.27 is in the table above but is a same-venue game (`NOT_FOR_TRAINING`): the builder refuses it. Training
  games are Irondequoit 06.15 and Fairport 06.06 (2,385 positive frames).
- Test samples are every human ball label of Lakefront 06.07 home (519) and Fairport 05.28 (62), not only the clips.
- A stored window is 512 px centred on the ball, so a 384 px crop can only put the ball within +-64 px of its centre
  (a 256 px crop: anywhere). Putting the ball anywhere in a 384 crop needs a window of about 768 px (`"store": 768`,
  about 2.25x the disk). The same holds for frames: `"radius": 4` allows 5 frames at step 2, not 7 with wider spacing.
- Not in stage one yet: extra positions from B rows on clip frames, crops around people as negatives, the size head
  (these games have no human-drawn ball sizes, so `--min-ball-px` refuses), and the in-air split (no labels for it).

## Factors (change one at a time from the baseline)
| # | Factor | Baseline | Variants |
|---|---|---|---|
| 1 | Frames each side | 3 frames (t-2, t, t+2) | 1; 5 (t-4..t+4); 7 with wider spacing |
| 2 | Extra channels | frame differences | temporal-median background subtraction; colour on all frames |
| 3 | Crop and zoom | 256 source px at 1x | 384 and 512 (need stored windows of 768 or more); 2x zoom on far crops |
| 4 | Ball size from geometry | none | rescale each crop so the expected ball is ~12 px; or keep pixels and add an expected-size channel |
| 5 | Position in frame | none | x, y in the panorama (and distance from the camera) as constant channels |
| 6 | Minimum ball size | keep all | drop or down-weight tiny positives; mask moving blobs below the smallest useful ball size (grass flicker), the floor scaled by position in the frame (needs factor 4) |
| 7 | Denoising (non-generative) | none | temporal median / mean of aligned background; never a generative filter |
| 8 | Motion shape | square box | streak length and direction |
| 9 | Harder labels | B only | ball filled in between two sure B sightings, after checking a sample by eye |
| 10 | Player positions | none | track players (easier to find than the ball); when the ball is lost beside a player who may hide it, keep searching there longer before B looks elsewhere. Saved B runs already hold person boxes. |

Augmentation: horizontal flip, colour and brightness, position jitter. **No scale augmentation**: ball size must match
the field geometry. A flip must mirror the position channels.

Factor 4 needs the per-game ray camera model (`docs/BALL_GEOMETRY_PHYSICS.md`, branch
`exp/framer-dynamic-calibration`); the flat homography is superseded.

Cold review, 2026-12-19: with 512 px stored windows a 384 crop can only put the ball within 64 px of its centre, so the
baseline crop is 256 (the ball can land anywhere). Fairport 05.28 (test) is probably the same field as Fairport 06.06
(training): read it as same-venue and quote Lakefront on its own. False finds are on random field crops until there are
negatives around people and static spots.

## Split, matched to B (Mark, 2026-12-19; replaces the locked test set below)

Train on games detector B trained on, test on games it never saw, so the two are compared on the same unseen games.
- Train: Lakefront 06.07 home, Pittsford 05.07 (18.28), Western NY Flash 05.30, BU15 06.07, Irondequoit 06.04 (every
  human ball label). Also trained by B but left out: Cuyahoga 03.21, Upper 90 05.10 and Chili 05.27 (share a venue with
  a gate game); Lakefront 06.10 and the 2024 games (labels not in the game folder, or other camera).
- Test: Irondequoit 06.15, Fairport 06.06, Fairport 05.28, Pittsford 06.01. Irondequoit is reported as headline.
- Reserved: Hilton 06.08, Lakefront Sullivan 06.06, gate games.
- Caveat: Pittsford 06.01 shares a park with BU15 and Lakefront 06.07. Results before this split (ds_v1) used
  other games and are not comparable.

## Test set, locked 2026-12-19 (before any baseline score)

- **Clean test: Lakefront 06.07 home, all 519 human ball labels.** Headline numbers are this game alone.
- Secondary, same field as a training game: Fairport 05.28 (62 labels). Reported separately, never pooled into the headline.
- Spencerport 05.31 stays the final check. No game moves between train and test after seeing a score.

## Where the ball can be (Mark, 2026-12-19)

A dome over the field, and sometimes out of bounds. The off-pitch hint is the field outline extended upward with a
margin: a mask channel with the pixels kept, never a filter. Human labels still outside the upward-open outline:
Lakefront 4/519, Fairport 05.28 2/62, Fairport 06.06 0/107, Irondequoit 84/219 (Mark checked: all out of bounds; outline fine; kept in training).
Player boxes cover 25 % of labelled balls (14 % even narrowed with the bottom quarter open): a hint only.

Near and far differ (Mark, 2026-12-19): beyond the near line, out-of-bounds balls on the ground are visible; beyond the
far line they generally are not, so **a ball above the far outline is in the air**. Report scores for those labels
separately (Lakefront: 160 of 519, a lower bound on airborne). Ground-position expected size does not apply to them.

## Measures
1**The goal is the ball's actual location (Mark, 2026-12-19)**, not merely keeping it in frame. Headline numbers are
location numbers: error within the ball's own size (15 px as a stand-in until sizes are used) and median error. Within
50 px is reported only as a diagnostic.

. Held-out human labels, crop placed with random offset: share found within 15 and 50 px, by far / middle / near and
   in-air; false finds on crops without a ball.
2. Replay as the hare between B sightings: share of human labels within 150 px and in frame, against the straight line
   and the motion-only hare v0 (Fairport 05.28 h1: median 137 px, 53 % within 150 px).
3. Cost per frame on the Xe laptop (DirectML).

## Results

**Baseline, 2026-12-19** (code e0afdca3, dataset manifest e66a24e2, onnx 41141dfc; 2385 training positives from 2 games;
256 px crop, frames t-2/t/t+2, differences; crop holds the ball at a random offset).
Lakefront: 63 % within 15 px, 70 % within 50 px, median 5.1 px (not airborne n=359: 69/77 %; airborne n=160: 49/56 %).
Fairport 05.28: 63/71 %. Training crops: 88 % within 15 px. False finds on empty Lakefront crops: 3.4 % at 0.3, 0 % at
0.5. Overfit check passed (100 % within 15 px).

Speed, baseline on an idle i7-1270P (onnxruntime 1.24.4, batch 1, 150 runs): 256 px crop 3.5 ms DirectML (Iris Xe),
2.4 ms CPU; 384 px 28.4 / 6.1 ms; 512 px 33.6 / 12.9 ms. Crop extraction from video not included.

**Scenarios and the pair, 2026-12-19** (baseline, within 15 px; speed from neighbouring labels, player boxes from the
person detector). Lakefront: clear of players 76 % (n=251), within 30 px of one 55 % (142), inside a box 44 % (126);
still 35 % (79), rolling 62 % (151), fast 81 % (171). Where the hare missed (Lakefront 194/519, Fairport 05.28 23/62),
the stored full-field detector rows had the ball as top pick 128 and 21 times, among candidates (median 12) 185 and 23
times (`tortoise.py`). The detector was trained on Lakefront 06.07; its training on Fairport 05.28 is not confirmed.

**Scope (Mark, 2026-12-19): choosing among candidates is the ball framer's job, which comes after detection.** The hare and
the full-field detector are judged on whether the ball is found at its true position, not on which candidate ranks first.

**Experiment 1, frames, 2026-12-19** (ds_v1 split; one run each). Within 15 px / 50 px. Lakefront: 1 frame 68/74, 3 frames
63/70, 5 frames 63/71. Fairport 05.28: 60/65, 63/71, 58/66. Extra frames with differences, stacked this way, did not help.

## Screening (2026-12-19)

Too many combinations to try them all: change one thing from the same baseline (30 epochs, ds_v2), keep what helps,
then combine only those. The baseline is trained twice (two seeds); a change smaller than that gap is not counted.
Training-only (`--aug`): noise, blur, motion, gamma, jpeg. Input filters (`--pre`, also applied when scoring and in
any later use): sharpen, clahe, denoise. Existing switches: colour on every frame, position channels.
No random rescaling (ball size follows from the camera and field geometry).

**Channels on and off (Mark, 2026-12-19).** Input filters can also be added as extra channels (`--extra`). With
`--channel-drop` whole groups (motion frames, position, each filter) are blanked at random in training, and the score
is then reported with each group blanked in turn. That is a guide to what a group is worth; a winner is confirmed by
training with and without it. Degradations (`--aug`) are not channels.

**What makes the ball stand out (2026-12-19, `filter_study.py`, 519 balls, Lakefront 06.07).** Share of crops where
the ball is among the 5 strongest spots: white and moving 56 %, whiteness 41 %, top-hat 40 %, frame change 26-30 %,
plain 27 %, denoise 26 %, local contrast 25 %, sharpen 24 %. Still balls: whiteness 58 %, top-hat 56 %, anything
motion-based 16-22 %. In the top 5 of at least one: 74 %. This measures a fixed spot filter, not the trained model.

**Held-out check of the filters.** Picked on Lakefront, checked on Irondequoit 06.15, Fairport 06.06 and Fairport
05.28 (388 balls); ball in the 5 strongest spots, picked game -> unseen: white and moving 56 -> 54 %, top-hat 40 -> 54 %,
whiteness 41 -> 46 %, plain 27 -> 37 %, denoise / local contrast / sharpen 24-26 -> 33-37 % (no gain over plain).
Top-hat and white-and-moving beat plain on all three unseen games; whiteness did not on Fairport 05.28 (14 %).

**All nine games (ds_v2, 2108 balls).** Top-5 share, 5 picking games (1212) -> 4 unseen (896): plain 31 -> 21 %, white
and moving 58 -> 34 %, top-hat 42 -> 35 %, whiteness 42 -> 29 %, sharpen / denoise / local contrast 28-32 -> 19-22 %.
Unseen, plain / white-moving / top-hat: Irondequoit 06.15 18/26/28 %, Fairport 06.06 37/54/54, Fairport 05.28 11/61/44,
Pittsford 06.01 10/21/25. Irondequoit is the hardest (ball in some filter's top 5 only 42 %).

**Screen result (2026-12-19/20, ds_v2, 30 epochs).** Within 15 px on all unseen games, baseline by seed: 4070 56.6 and
54.1 %; 1060 55.4 and 56.9 % (1.5-2.5 points of chance). Every degradation, input filter, colour, position and the
three spot channels landed at 53.2-57.3 %: **none beat the baseline**. The fixed-filter study did not carry over to the
model. 100 epochs: 57.8-58.7 % (small gain); 1, 3 or 5 frames made no difference. Training crops reach 90 % (30
epochs) to 97 % (100), so the gap to unseen games is data, not capacity; a learning curve tests that next.

**Learning curve (2026-12-20, 1060, two seeds, equal training steps).** Within 15 px on all unseen games: 600 samples
50 %, 1200 54 %, 1800 55.5 %, 2426 59 % (Irondequoit 33, 37, 39, 43 %). Still rising: more data is the lever.
**Added data:** a reference model's finds on four training games (confident, consistent, moving; 4350 kept; agreed with
a person on 102 of 116 comparable frames). Caveats: about 6 % are from outside play; only the training venues.

**Added data result (2026-12-20, ds_v3, 1060).** Within 15 px on all unseen games: 30 epochs 60.5 and 62.2 % (human
labels only, same machine: 55.4-56.9), 100 epochs 62.2 % (human only on the 4070: 57.7-59.5). Irondequoit 45-47 %
(38.5-41.5). Outside the seed spread: more data helps, even from the same training venues.

**Measure changed (2026-12-20).** A hit is now judged in ball diameters (size from the field geometry; far-line size for
balls beyond it): *on the ball* = error <= max(D/2, 3 px). The fixed 15 px figures above are kept as recorded. On 896
unseen balls: human labels only 47-50 % (30 epochs), with the added finds 55-57 %. By size: small (<6 px) 54 -> 59 %,
mid (6-15 px) 26 -> 35 %, big (>15 px) 65 -> 73 %. Irondequoit 32-35 -> 38-40 %. Mid-size balls are the weak band.

**Irondequoit 06.15 dropped from scoring (2026-12-20).** Many of its labels, converted from a trimmed video, sit on the
wrong raw frame (the marked image matches the raw video several to 26+ frames away). Not repaired; its scores above are
unreliable. Pittsford 06.01 and Fairport 05.28 labels could not be checked against the marked images.

**Future experiment (2026-12-20): detector B plus the framer against the reference camera path.** Unseen games with
both a person's ball labels and that camera path: share of labels in view, and camera motion, scored the same way.

**Current focus: the tortoise and hare loop** (`follow.py`): the hare on every frame on its own crop, the full-field
detector only when lost, and the hare working backwards from where it was found again.

**Hare's own split (2026-12-20, replaces the venue and matched-split exclusions above).** The camera is set up afresh
each game, so a shared venue does not matter. Never trained on: the final-check games, the three test games (Fairport
06.06, Lakefront Sullivan 06.06, Pittsford 05.07 with its 503 labels, held out 2026-12-20 for test power) and Irondequoit 06.15 (misplaced labels). Everything else is training data.
Comparisons with the full-field detector are fair only on games it did not train on.

## Iteration
Build one crop dataset (several frames per sample, stored once), then train small models in minutes to an hour on the
RTX 4070. Baseline first; a factor is kept only if measure 1 or 2 improves. Training code gets a cold review before
its first real run.

## Label review, 2026-12-20

B's wrong picks were studied on 1,085 labelled frames (7 games). B ranks the real ball first in 73%, lists it but ranks something else higher in 20%, never lists it in 7%. No single feature (colour, shape, position, size, motion) separates the wrong object from the real ball across games; the wrong object is mostly a real ball (a second or spare ball, a ball held by a person) or part of a person. A candidate nearer to where the ball was a moment ago does separate them, but only within about 2 s: a ball can cover most of the pitch in a few seconds, so the reach is time-scaled and in metres (35 m/s plus 3 m slack), which `follow.py` now applies (`vmax`).

23 of the frames where B never listed the ball had the human label on empty ground. The owner looked at all of them:
- 9: a ball is clearly elsewhere in the frame and the label is displaced (the owner confirmed which pick is the game ball);
- 9: no detector found the ball; the owner placed it by hand or marked it not visible;
- 3: warm-up; 2 left as they are (unanswered).
A scan of 80 frames either side of each found no ball at the labelled spot at any offset, so these are not a frame offset.

The 17 changed rows are written in place in each game's `ball_labels.jsonl` (Chili 05.27 11, Sullivan 06.06 4, Fairport 06.06 1, Lakefront 06.07 home 1). Next to each file: `ball_labels.fixes-20261220.jsonl` (the old row, the new row, the line and the reason for each change) and `ball_labels.jsonl.before-20261220` (the file as it was). Corrected rows carry a `label_fix` field with the old action and position. Datasets built before this date hold the old rows.

Warm-up, halftime and post-game frames are out of every score, dataset and mined claim: the halves come from each game's human-checked `game_state`, and a game without phases is refused. Fairport 06.06 had 126 of 206 labelled frames in halftime and its first half starts at frame 0 because the video start is truncated; its end is truncated as well. Its kickoff has to be set in the phase editor before its numbers are trusted.

## Iteration protocol: one track, round by round (2026-12-20)

### Goal
One continuous track of the game ball over a whole 90-minute game, from a cheap model on every frame (the hare) that asks the full-field detector (the tortoise, B) for help only where it cannot see the ball. The camera framer consumes the track, so the number that matters is **ball in frame**. Budget (owner): a 90-minute game processed in at most 8 hours, ideally under 4, on the Xe laptop.

Budget arithmetic (from the measurements in the S: perf notes, not re-measured for this loop): about 251 ms per tile and about 75 tiles for a full-field pass on an 8K frame, so about 19 s per tortoise pass. 8 h leaves about 1,400 passes (1.3% of 108,000 frames), 4 h about 700 (0.65%). The hare's own time per frame on the Xe is **not measured yet**: measure it before any claim about hours.

### Signals, per round, per test game, reported with counts
Test games (never trained on): Fairport 06.06, Pittsford 05.07, Lakefront Sullivan 06.06. Gate games stay for the final check only.
1. **Ball in frame** (framer on the loop's track, labelled frames): headline. Short and long stretches apart.
2. **On the ball** (within one diameter, at least 6 px): the loop's own accuracy.
3. **Failure split**: right ball / claimed another ball / claimed nothing; claims on frames where the person saw no ball.
4. **Why wrong** (needs B's candidate list at those frames): hare wrong while B's top pick was right; B listed the ball but ranked it lower; B never listed it.
5. **Cost**: tortoise passes per 1,000 frames, converted to Xe hours; hare ms per frame once measured.
6. **Pictures** of a sample of wrong claims, looked at by the author each round (spare ball, player, marking, other).
7. **Mining**: the wrong-claim rate is measured on the unseen games (signal 3), never on the training games: it falls there by memorisation once the claims are trained on. The mined set only supplies data. Mined claims are only what the loop itself claimed going forwards (not frames filled in afterwards), capped at 5 per still spot and 150 per game, and a window is dropped if it holds any human-labelled ball of that game. Claims on frames where the person saw no ball are not mined yet (their positions are not recorded: record them next run; `out_of_play` frames hold the real ball and stay out).
8. **Training health**: the per-sample score on the test samples (as before), seed spread.

### Roles of the test games
Fairport 06.06 has been used to choose the 1 s wait, the centre rule and the game-ball rule, so it is a **dev** game from here on. The test games are Pittsford 05.07 (144 labelled frames in stretches) and Lakefront Sullivan 06.06 (tiny: 8 frames in stretches), so test power is thin until the whole-game check against the reference model exists. Baselines on the same stretches, to read ball-in-frame against: a camera fixed on the field centre, B alone at the labelled frames, and the reference model's own track.

### Comparing two versions
Same frames, paired by frame. A difference counts only if it is larger than the seed spread (two seeds minimum for any claim about a training change) and larger than the sampling noise. Labelled frames sit in a few stretches, so the effective sample is the number of stretches, not frames: report the stretch count and a bootstrap over stretches; 5 points at 300 frames is a floor. Selection among variants is done on the test games together, never on one game; the gate games are touched once, at the end.

### One round
1. Verify the inputs: commit, dataset and label hashes, seeds, split. 2. Train (two seeds, with and without the change). 3. Score on the test samples. 4. Run the loop on the three test games and on the mining games. 5. Fill the signals above; look at pictures. 6. Decide: keep, revert, or change the next thing; one change at a time. 7. Record in EXPERIMENTS.md (append-only) with commit and model hashes. 8. Mine the new wrong claims for the next round.

### Stop rules
Stop iterating a lever when a round's change in ball-in-frame is inside the noise on the test games and no failure class in the split has moved, or the target is met. Target for now: ball in frame at least 90% on the test games; tortoise passes are reported against the 1.3% budget but are a constraint to design towards, not yet a pass mark (B ranks the ball first only about half the time). Measure the hare's ms per frame on the Xe, with 8K decode, before round 1: decode is the ceiling. Revisit the target with the owner after round 2.

### Known limits of this plan (to be closed, not hidden)
- The test stretches are where a person found the ball, so they favour ball-visible play. A full-game check is needed before saying "one track": run the loop over whole unseen games and compare with the reference model's confident detections, with the owner settling disagreements.
- Mining on the games the hare trained on understates its mistakes. Mine unlabelled games through disagreement with the reference model too.
- The geometry diameter is about 1.9x smaller than the sizes the owner measured, so "on the ball" is strict; ball in frame is the fairer headline.
- The framer here plans offline with some lookahead; live framing will be a little worse.
- Hard negatives teach the hare to suppress still balls, which a free kick or goal kick also is: watch the loss on real still balls (restart frames) and cap duplicates.
- What B trained on (16 games, from the 2026-12-10 decision record): Fairport 05.28 and 05.30, Pittsford 06.01, Hilton 06.08, Chili Vortex 05.27, Lakefront 06.07 and 06.10, **Pittsford 05.07**, BU15 06.07, Cuyahoga 03.21, Upper 90 05.10, Western NY Flash 05.30, Irondequoit 06.04 and three 2024 Dahua games. B has not seen Fairport 06.06, Lakefront Sullivan 06.06, West Seneca 05.31, the gate games or Irondequoit 06.15. So on the hare test game Pittsford 05.07 the tortoise runs on a game it trained on and looks better than it will on a new game; any B-related result there (wait length, local look, candidate picking) needs a B-unseen game to confirm. The hare trains on games against the same opponents as its test games (different days and camera set-ups, per the owner).
- Cold start: the first ball chosen sticks. Use the kick-off time and the centre spot as a prior at game start.
- The half-second rule (owner) vs the one-second wait (better on Fairport): resolve with the owner after round 1.

### When to ask the owner (and when not to)
Ask when: a definition decides a result (which ball is in play at a cold start with several balls); two independent sources disagree on a frame and the answer changes training data (reference-model confidence 0.6 or more against B's top pick: at most about 60 clicks); a result sits inside the noise and at most about 100 more labels would settle a decision; the evidence contradicts a stated rule; the Xe cost comes out far from the budget; anything deletes or overwrites data. Do not ask about empirics: run the experiment. Escalate to a cold review (no Codex, no Fable) before each training round's config and before adopting a change.
Stall rules: a job past twice its estimate is investigated; running jobs are checked hourly for progress, not just liveness; the same failure twice means a change of approach or a report.

## Next rounds (planned 2026-12-21, rules fixed before results)

**Where this stands.** v7 (corrected labels, phase gate) is the first hare dataset that holds out
Pittsford 05.07: the v2 to v4 runs trained on it, so their Pittsford scores are not test scores.
Compare old and new models only on Fairport 06.06 and Sullivan 06.06. First seed: adding the
loop's wrong claims as negatives changed nothing (88 % vs 88 % within 15 px on 766 test balls).

**Rounds, in order. Each starts only if the rule before it says so.**

| # | Question | Run | Decide |
|---|---|---|---|
| 1 | Do the loop's wrong claims help? | base and mined, 3 seeds, 30 epochs (running) | keep only if mined is >= 2 points better on all 3 seeds; else drop mining |
| 2 | Are 30 epochs too few? | base, 100 epochs, seeds 0 and 1 (running) | adopt 100 if both gain >= 3 points; if so, repeat round 1 once at 100 |
| 3 | Does the better hare follow the ball better? | the loop with the adopted model, on the test games | on-ball and ball-in-frame; this is the number that decides |
| 4 | What is the loop's largest error? | frames of each wrong or missed ball, sorted: other object, lost on the far side, warm-up, label | the largest class picks round 5 |
| 5a | wrong object | score B's candidates with the hare, then follow each for a few frames | |
| 5b | lost on the far side | B on the far band only, hare for near and middle | needs near and middle >= 95 % first |
| 5c | motion or arcs explain it | image-space arc fit, checked against the confirmed flights | |
| 6 | Is it fast enough? | hare time per frame with 8K decode and cropping on the Intel Xe | no hours claim before this |

**Known weakness of round 3.** The loop's test stretches are thin: most scored labels are
Pittsford's, Fairport has about 46, Sullivan 2. Before round 3 decides anything, pick dense stretches
on Sullivan and Fairport to label (a small, one-off ask).

**Before any job is queued** (each item failed once on 2026-12-20 or 12-21):
1. Free disk on the target drive covers the job's inputs and outputs plus 5 GB.
2. A real train, export and score on a tiny set runs in that machine's environment; an import check is not enough.
3. The job log captures stderr.
4. Every finds and claims file in the spec matches its game's `game.json`, and every game has phases
   (check all games at once, not the first failure).
5. No test game appears in the training spec of any model being compared.
6. One scratch folder per job, removed when it ends, including on failure.

**Waiting for the next dataset build:** five games now have phases (2025.04.12 indoor, 05.12 RNY,
07.02 and 07.16 Lakefront, 07.07 Honeoye Falls). All five finds files are stale after that edit and
need the same checked re-stamp as Westside. No rebuild until round 2 has decided the training length.

### Correction, 2026-12-21: the loop test cannot decide anything yet

- Fairport's loop score comes from one 24-second window (frames 47648 to 48168, 46 labels), and two
  seeds of the same model put the ball on target in 9 % and 37 % of it. Sullivan has 8 labels. Only
  Pittsford has a usable number of labels (144).
- So: (1) merging the unused dense label sets for the test games moves ahead of everything that
  judges the loop; (2) mining is **not** dropped on the single-frame test alone, which does not
  measure following the wrong object: judge it in the loop on the larger label set; (3) every loop
  comparison runs all seeds; (4) time the hare on the Intel laptop now, not last.

### After an independent review, 2026-12-21

Checked in the files and accepted:
- The single-frame `within_15` figures count the best peak at any confidence. At confidence 0.5 the
  v7 base seed 0 model finds 80 % (the older ref_e100 model 89 %, having trained on Pittsford). The
  loop needs 0.3 or more, so report the thresholded figures.
- `score.py` drops each label's hand-drawn diameter, so no score is size-relative yet.
- `follow.py` saves wrong-claim pictures from the newest decoded frame, not the frame of the claim
  (`hare_model.add(t, img)` with `now = t - ahead`). Fix before any failure sorting by eye.
- Training augmentation is unseeded (`train.py`), so a seed does not reproduce a run.
- Loop stretches are derived from the labels, so adding labels changes the replay. Fix the replay
  intervals in a committed file and replay every model on them.
- B trained on Pittsford 05.07 and Fairport 06.06 is a dev game (both already said above), which
  leaves Sullivan as the one test game neither model has seen.

Decision rule for a training change (replaces the 2 and 3 point rules): three seeds, the same frozen
intervals, paired ball-in-frame per stretch. Adopt at a mean gain of 5 points or more with the 95 %
lower bound above zero and the run inside the time budget; retire it if the upper bound is below 5;
otherwise inconclusive. Report the number of stretches, wrong-lock duration and time to recover, and
a fixed-centre camera as the baseline.

### Loop benchmark, agreed design (2026-12-21; replaces the rule above where they differ)

- Three games neither B nor a v8 hare trains on: Lakefront Sullivan 06.06, West Seneca 05.31 (14.40),
  Fairport 2025.07.22. Ten stretches each, ten labels one second apart, drawn at random in active play
  before any model ran. 30 stretches; never redrawn because a ball is hard to see.
- Replay: unscored lead-in of 181 to 200 frames (seeded per stretch, the same for every model), the 9 s
  scored span, then 2 s plus the model's lookahead. Tracker and camera run over all of it; only the ten
  labelled times are scored. `follow.py` needs an explicit interval input instead of label-derived
  stretches.
- Ball-in-frame is the only measure of success, under two cameras: the production planner, and the
  same planner held at a 52 degree horizontal view, lost or not (a lost tracker otherwise widens to
  58 degrees, about 30 % wider than a slow tracked ball). A stationary centre camera at 52 degrees is
  the floor.
- Adopt a change when the production camera gains 5 points or more with the paired 95 % lower bound
  above zero, the fixed-width camera also gains with its bound above zero and beats the stationary
  camera, and processing stays inside 8 hours. Three seeds, games weighted equally. On-ball and wrong
  claims are diagnostics, not a veto.
- These labels measure framing. How long a wrong lock lasts needs a separate dense review of failure
  episodes.
- West Seneca and Fairport 2025.07.22 can only be judged by hares trained without them (v7 trained on
  both).

**In the code, 2026-12-21** (not yet run on a game): `follow.py --intervals loop_intervals.json`
(required for test runs) with both cameras and the stationary floor; every trainer path requires
`--holdout training/holdouts/hare.json` through the shared label reader, and `train.py` refuses a
dataset built without it, so datasets up to v7 must be rebuilt before training with this code.
After review the same day: training samples come from the halves only; the benchmark camera gets
the production field depth; a model must record the current hold-out (v7 cannot run the benchmark);
benchmark answers come from the `__loopbench` sets; a stretch with undecoded frames is left out.

### OPEN: dense failure review (how long a wrong lock lasts)

The loop benchmark's one-per-second labels cannot measure it, so it is its own step and **no hare or
loop change is called finished without it**.

- **When:** right after the first run of the loop benchmark, on the adopted or best candidate, and
  again after any change meant to reduce wrong locks.
- The wrong-claim picture now shows the claim's own frame (fixed 2026-12-21).
- **Episodes:** every run of benchmark failures (ball out of frame, or a claim on something else).
  Sample at most 20, spread over the games, longest first for half of them and at random for the rest.
- **Labels:** each episode from 2 s before to 2 s after its failures, every 4th frame, the owner
  checking the model's claim against the ball (confirm or click; not click from scratch). State the
  click count before asking.
- **Report:** how long each wrong lock lasts, what it locks on, what ended it (B, itself, nothing), and
  forward claims separately from backward repairs. These are diagnostic: episodes are picked by
  failure, so the figures are not rates over the game.
- **Done when:** the results are in this file and the largest cause has a named next experiment.

### OPEN: a label stays with the picture that was judged (owner's requirement, 2026-12-21)

Agreed with review, in build order:
1. `far-label.html`: no verdict or click unless the image shown is the current frame's and has loaded;
   neighbouring frames view-only; advance only after the server confirms the save.
2. Copied answers must carry the same game, segment and frame as their source.
3. One extractor (`segment_decode.py`) makes labelling images and returns segment hash, stream, pts,
   time base and frame index; every requested frame exactly once.
4. Each review image gets an id from that identity, its crop and rotation and a SHA-256 of the served
   bytes; the answer must name it at save and at merge.
5. Audit existing rows against their stored images: verified, mismatch, ambiguous or unverifiable.
   List, do not rewrite.
Similarity fingerprints are audit evidence only, never a way to assign a frame.

Storage: history of label files and judged images on a second machine (ZFS snapshots proposed by the
owner). One-off copy of the label, manifest and game files taken 2026-12-21 (private, outside git).

### Rounds 1 and 2, results (v7, 766 test balls, within 15 px at any confidence)

| run | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| base, 30 epochs | 87.9 | 88.6 | 89.2 |
| mined, 30 epochs | 88.0 | 88.8 | 87.5 |
| base, 100 epochs | 89.3 | 89.8 | not run |

Round 1: mining does not improve the single-frame figure; it stays undecided until the loop benchmark
can judge wrong locks. Round 2: +1.4 and +1.2 points, under the 3 required, so 30 epochs stays.
Next is the v8 rebuild: held-out games and sets applied, West Seneca and Fairport 07.22 included in
the hold-out, merged label files, re-stamped finds for the five re-phased games.

### Owner's ideas and the order to test them (2026-12-21)

Owner: window size by ball speed; do not throw away a weak pick that follows the track on the far
side; have the full-field detector look near the last position first; more input channels (velocity,
last position, players, outline, static objects). Agreed order after review; steps 1 to 8 need no
training, v8 runs unchanged, the frozen benchmark is for confirmation only:
1. Confidence against distance and size on saved scores.
2. Saved `w20`, reach and `ladder_w20` results on the same stretches (fix first: forward claims from
   `local` and `ring` are not counted as forward).
3. Per-frame trace in the replay (predicted centre, crop, velocity, misses, peaks, rejections, B
   candidates); classify the first cause of each loss.
4. Local B without the ring search: around the last position against around the predicted one.
5. Better restart choice (track continuity, motion, static spots).
6. Compare a 384 px window with a second 256 px crop along the predicted direction when uncertainty
   increases. Evaluate crop coverage separately from the acceptance gate.
7. A separate, lower threshold only for continuing an established track.
8. Player, outline and ball-size signals on saved candidates.
9. Train the one or two new channels that helped.
10. Benchmark, three seeds, and time on the Xe laptop.

Step 1, first look (v7 base seed 0, single frames, within 15 px). Picks scoring 0.2 to 0.3: far 6
right and 18 wrong, middle 0 and 4, near 1 and 0. A lower threshold by itself would add more wrong
picks than right ones; it needs the track condition of step 7.

### Revised order (2026-12-21, after the owner's second round of comments; replaces the ten steps above)

Owner: wind and a moved tripod; arcs matter; the game ball stays on the field and a new ball becomes it
at a restart; maximum speed; players hide the ball, and ball and player velocity help; pixel limits
must depend on position in the picture and on the field; read the frame rate from the video; say which
B the 19 s refers to; the ball can leave the top of the picture and return elsewhere (ballistics);
"why were we wrong" matters most.

1. Count `local` and `ring` claims as forward; name the exact B file behind the 19 s; check frame times.
2. Confidence against size, and the saved `w20`, reach and ladder runs.
3. Trace development losses and name the first cause of each (at least 80% of episodes, and check the
   leading cause without the Fairport goal-object episode). Up to six cases for the owner.
4. Wind displacement from static points; elapsed time in place of frame count; errors by position.
5. B restart choice: continuity, reach, static spots, game-ball handoff at restarts.
6. Local B without the ring: last position against predicted.
7. Hidden-ball handling; then ball and player velocity together.
8. Larger window only for proven prediction misses, acceptance radius with it.
9. Flight prediction on the confirmed arcs, then high-ball and re-entry searches.
10. Lower threshold only on an established track.
11. Screen outline, player, position, velocity, size and static channels on saved candidates.
12. Train one or two channels.
13. Benchmark with three seeds, dense failure review, Xe timing.
Steps 5 to 10 run only for causes step 3 shows. Adoption rule unchanged.

Owner's time, in order: the three benchmark sets; then at most 18 judgements on the traced losses; then
either top-of-picture exits (at most 16) or occlusion and replacement cases (at most 12), whichever
step 3 points to. Stop when more answers cannot change which experiment runs next.

### Owner, 2026-12-21: arcs, players, timing

- **Arcs.** A skewed or off-square camera bends the flight path as seen, and the field outline shows how
  it is skewed. Use the outline for the camera's aim. Known limit (`docs/BALL_GEOMETRY_PHYSICS.md`
  G7-G10): painted lines fix the shape only up to scale, and fitted camera heights (1.3 to 3.2 m on
  most games) miss the real 3.7 to 4.9 m. A measured camera height and field size per game would pin
  the scale; ask when step 9 starts.
- **Players.** Context, not a filter: at least one player is almost always moving toward the ball.
  First test on saved candidates: does "players near and moving toward it" rank the real ball above
  wrong picks, many of which are on players' kit and feet.
- **Timing** (Xe speed) is set aside: work on the hare's accuracy. The 8-hour budget still stands as
  the final constraint.

### Owner, 2026-12-21: improve step by step (replaces the 5-point adoption rule above)

No fixed gain is required to keep a change.
- Loop changes (no training): keep a change that shows the ball in view at more labelled moments than
  it loses on the practice games, replaying the same frames. Report moments gained and lost.
- Training changes: keep when the average over three seeds is higher; runs differ by chance, so one
  seed is not enough.
- The frozen benchmark is a progress check after a batch of kept changes, not the judge of each one,
  so the hare is not tuned to it. Report the score with its spread.
- The 8-hour limit still applies.

### Owner, 2026-12-21: use the framer's logic to decide where the hare looks

Yes for choosing the ball, not for aiming from the camera path (it is smoothed and lags on purpose).
`inference/experiment_framer.py` already removes fixed responses, picks one track by score, field
speed, miss and restart costs, and bridges short gaps; `inference/ball_tracker.py` has player
density, out-of-bounds restart spots and aerial bridging. It needs the whole clip and only sees rows
that were looked at, so:
1. Hare looks forward a few seconds and keeps its top few peaks, not only the best, with B's rows.
2. The framer's tracker chooses the track over that window.
3. Its gaps and doubtful spans say where the hare or B looks again; its recent motion aims the next crop.
First test, no training: run that tracker over the replay's rows on the practice clips and compare
ball-in-view with the loop's own choices. Comes before writing more choice rules into `follow.py`.

### Why the loop lost the ball (2026-12-21; traced replay of the old loop, v7 seed 0, main version)

Replay matches the saved run exactly. 23 loss episodes, 97 failed labels, 53.7 s, first cause of each:

| First cause | Episodes | Time |
|---|---|---|
| B restarted on the wrong thing (all 7 picks outside the outline; ball in B's list in 5) | 7 | 22.3 s |
| Hare took another object with the ball still in its crop | 9 | 12.7 s |
| Ball hidden by a player (12.85 s is one Fairport goal episode) | 3 | 15.7 s |
| Weak score on the real ball, rejected | 4 | 3.1 s |
| Ball outran the crop or acceptance radius | 0 | 0 |

The ball being far outside the crop is the result of a wrong jump carrying its velocity for up to 20
frames, not the cause. True labels are every 8 frames or more; what was taken and whether the ball was
hidden are read from filmstrips. Order that follows: (a) keep a continuing track against other peaks
and choose restarts with the framer's tracker, field and static evidence; (b) drop the carried
velocity after a doubtful jump; (c) hidden-ball handling. Larger windows drop to the bottom.

### Owner, 2026-12-21: feed a strong later find back into the gap

A strong detection a few frames later should update the miss and give a better line between the two
detections. Today `_look_back` walks back from the late find only, centre updating step by step,
and fills skipped frames with a straight line. Test a two-anchor look-back: aim each earlier frame
along the line (the flight arc where it applies) between the last good position before the gap and
the find after it, search there, update the path from what is found, redo the fill, and replace the
carried velocity with the repaired path. The arc fit gets the same loop (arc, look along it, refit,
redraw), judged by hidden-middle error.

### Owner, 2026-12-21: follow competing ball paths

Count eligible peaks before committing to one path. In two practice traces, 86% of recorded
forward crops had zero or one eligible logged peak. The five-peak trace limit means five is an
observed maximum. The full-field detector also returned up to six eligible candidates in these
traces. One short Pittsford enumeration started with four, reached 14 live paths after local
splits, and used 48 crop inferences across five frames. Merging paths within 6 px in both position
and velocity lowered that to 26 in this clip while retaining paths that matched the owner label.

The first closed-loop arm is `--variants w20,w20_parallel --no-framer` with the practice intervals
and the two practice games. It follows all distinct eligible peaks at a fork for five frames,
without splitting again during that contest. Compare support before switching. Scoring must record
labelled framing gains and losses, ambiguous contests, additional crops, and any correct claims
lost while replacing a provisional path. The short exhaustive enumeration is a separate cost
diagnostic. Assess merging and competitive path selection before using recursive forks in a loop.

### Owner, 2026-12-21: scale the hare's gate to the pitch

Compare `--variants w20,w20_field_gate --no-framer` on the same registered practice stretches.
For the field gate, map the predicted position and the candidate to the pitch plane and compare
the distance to 3 m of existing slack plus one frame at 35 m/s. At 20 fps this is 4.75 m. In the
source image the gate changes with depth and direction. Use the old image gate where the field
fit is unavailable or the projected points lie outside the pitch extended by the slack. This is
an acceptance experiment around the existing velocity prediction. Keep crop size, candidate
scores, restart ranking and camera settings fixed. Compare framing and correct claims by seed,
including the far-field restart case separately from fresh evidence.

Replay the full two-by-two-by-two comparison with the same candidate inputs and camera settings.
Use `--dev-intervals` and `--no-framer` when testing the parallel versions. The eight `--variants`
are `w20,w20_field_gate,w20_parallel,w20_restart,w20_field_gate_parallel,w20_field_gate_restart,w20_parallel_restart,w20_field_gate_parallel_restart`.
Compare each feature against the arm with the same other two settings. Keep scored visible-ball
claims, claims at empty labels, and ball-in-frame separate. Use the pitch gate on challengers too
when enabled. A switch carries the winning track's most recent credible position for the next
restart.

### Owner, 2026-12-21: predict motion from the ball and the camera

Use source frame timestamps and camera-aligned coordinates. On the ground, predict a continuing
velocity with room for slowing on grass. Treat a large change as provisional until the incoming
track is near a plausible player, post, or ground contact, or several observations corroborate a
new path. Preserve short foot and header contacts. Restart ranking and scene-relative persistence
remain useful for separating a stationary game ball from a spare. Use local projection uncertainty
before turning image displacement into metres. Apparent ball size and shape are soft cues, especially
at four or five pixels. Track airborne motion on camera rays with gravity and a separate bounce or
landing hypothesis. Use a corroborated recovery to check earlier positions, including frames with an
existing claim. Score boot and clutter rejections alongside real kicks, bounces, and occlusions.

### Owner, 2026-12-21: wind stabilization early, and use its data

Measure the per-frame camera shift once per game, before detection (phase correlation on the L/C/R
background bands, cumulative excursion against the segment reference), and keep it as derived data
next to the video with a README of how it was made. Uses, in order: (1) rate each game for wind from
the measured shift as well as from audio; (2) align the t-2 and t+2 frames to t before the diff
channels (inference only, then retrain if it helps); (3) correct the polygon and predicted positions
by the shift. Check first how much of the diff energy is shake on windy games, and the hare's hit rate
raw against aligned on practice games. Running in the wind task. EXP-BALL-57: no effect for the old
detector at moderate wind, so the gain, if any, is in the diff channels and the extreme tail.

### Owner, 2026-12-21: test alignment, contact evidence and ball dynamics together

Use original frame timestamps and one versioned camera transform per frame. Fit to static background
across the panorama and verify against independent patches. Compare translation with a roll or
locally varying correction where bands disagree. After a tripod move or cut, establish a new
reference and restart velocity history. Keep the raw pixels and coordinates for source-match scoring.
Carry the transform and its confidence into ball positions, player boxes, field/goal geometry and
motion measurements. Keep a stale or unreliable correction visible to the tracker as uncertainty.

| Comparison | Inputs held in common | Question |
| --- | --- | --- |
| Raw vs aligned temporal images | Center RGB, crop, model weights, candidate thresholds, owner labels | Does warping `t−2` and `t+2` to `t` improve detection in the same crop? |
| Raw vs compensated coordinates × existing tracker, motion only, motion plus contact | Image-input choice from the first comparison, models, restarts, timestamps, camera, practice clips | Does stabilizing coordinates improve the motion model? Does added contact evidence help more after alignment? |
| Motion plus contact with intact vs degraded player inputs | Same motion model, camera transforms and frames | How much does the result depend on player recall, timing and identity? |
| Recovery on/off, then camera response on/off | Winning detection and motion evidence | Does corroborated look-back repair prior wrong claims? How much ball-in-frame comes from following the right ball or from camera behavior? |

Derive player evidence from same-frame detections associated in compensated coordinates. Use proximity
to the incoming ball track, a plausible foot or head contact and player-relative motion. A candidate
that follows a head can be clutter. A ball separated after a header still has independent evidence.
Distinguish missing inputs, an empty detector result and ambiguous association. With unknown contact,
keep both credible hypotheses or require another observation. Avoid an exclusion based on a full
player box. Test false negatives by omitting player inputs on a recorded matched subset and report
both full-sample and input-present results.

Use restart ranking as the reference on the same registered practice clips, with ground rolling and
an airborne hypothesis evaluated separately. Include calm and measured gusts or camera movement,
real kicks and headers with and without detections, stationary spares, occlusions, foliage, posts or
bounces, re-entry and camera recovery. Compare by source stretch and seed. Record registration
residuals, hand-checked contact recall, invalid velocity jumps, recovery latency, correct claims lost,
false claims and paired ball-in-frame at production and fixed zoom. Leave the frozen set for the
combined change after practice tuning.

### Closed-loop recovery experiment

Use `w20_restart` as the control and cross the velocity hold with occupied-frame repair. The four
variants are `w20_restart,w20_restart_hold,w20_restart_occupied_repair,w20_restart_hold_occupied_repair`.
On a large displacement after a credible run, keep aiming along the incoming track and give one
challenger the changed-motion crop. Commit it only if it has better sustained support across the
existing five-frame contest. A continuing eligible peak can maintain the incoming path through the
suspect observation. For repair, use a confirmed change of path or a full-field restart supported by
two subsequent Hare finds. Trace actual backward observations across earlier claims. Require a
contiguous supported path and a geometric conflict before replacing previous claims. Compare forward
digests and the full-field search schedule to verify that repair itself acts on the final path.

Replay the original Pittsford practice segments first and extend to the exact June Fairport practice
segment around frame 47640. Use the same decoded frames and B candidate inputs across arms. Score
framing with the production camera and fixed 52° view, correct final and forward labels, false claims,
and crop and B calls. Inspect any lost correct claim against its actual source sequence before
choosing the next variation.

After tracing a delayed recovery on the first pass, compare
`w20_restart_quick_hold_occupied_repair`. It may release the hold after two consecutive strong
Hare detections on the challenger when the incumbent has no follow-up hit. Keep the ordinary
five-frame decision for other contests. Reuse parent outputs on runs that never started a hold,
decode the same frame set when replaying the affected runs, and check the rule on Fairport as well
as the source clip where the delay was diagnosed.

### Owner, 2026-12-21: hand off from the player to the separated ball

While a ball is in contact with a player or temporarily hidden, a nearby player position can keep
the camera on the play. Track it as a provisional camera cue with uncertainty. Preserve the
independent ball state before the occlusion and avoid deriving ball velocity from the proxy. Keep
looking for separation from the foot, head, or moving body, including separation while both objects
are still inside the same detected player box. Confirm several weak responses or a clear independent
ball trajectory, then hand the tracker back to the ball. Recheck disputed earlier claims with that
trajectory when there is evidence to repair them.

Measure time from visually verified separation to the first correct independent forward claim. Also
measure production ball-in-frame during contact, through the handoff and during the following play.
Count false handoffs while a player still controls the ball, and missed or ambiguous person inputs.
Compare delays against restart ranking and score final recovery separately from live handoff timing.

The `w20_restart_handoff_repair` probe seeds the challenger at the new observation. It waits for
measurements before estimating new velocity, since the distance from a player's boot to the ball
can be a change of target rather than a ball displacement. Two strong challenger observations
can take over while the incumbent's recent evidence remains weak. Compare it with restart ranking
and the earlier confirmation arm on the diagnosed Pittsford and Fairport source clips. This first
probe uses detector evidence. The next player-conditioned test needs dense synchronized person
tracks to distinguish an attached proxy from a separated ball across more plays.

A change from a player proxy or a corrected observation resets the aim. It supplies no measure of
ball velocity. Fit the ball rate only to repeated observations associated with the same ball, in
camera-compensated coordinates and at the source presentation timestamps. A gap changes the elapsed
time in the fit. Detect changes in velocity over time using the optical measurement uncertainty.
Keep that rate separate from the rate of separation relative to the player. Use the same time-based
continuity check before inserting a backward repair, so strong peaks on different objects cannot
form one apparent ball path. Test the rate with every frame and with skipped observations at known
timestamps, as well as on real kicks, occlusions and corrected tracks.

`w20_restart_timed_handoff_repair` compares the existing handoff arm with a rate-checked suffix of
the challenger observations. Use the exact presentation timestamps. A corroborated switch carries
the fitted rate from the suffix only. Its backward rewrite uses only observations on that same
suffix. Keep the ordinary full-field restart repair as the comparison. Score release delay, correct
claims lost and gained, and production and fixed-zoom framing on matching practice frames.

Also probe `w20_restart_provisional_timed_handoff_repair` when the longer confirmation loses a real
ball. Two strong, adjacent challenger observations can move the aim while the incumbent is weak.
With only those observations, start velocity at zero and leave prior output intact. The next valid
observation establishes motion relative to the new target. A longer coherent suffix can supply a
rate and a bounded backward rewrite. Compare the delayed Pittsford case and the full Fairport
practice stretch with both the nominal handoff and the strict rate comparison.

### One game-ball track through play and restarts

Use the human half boundaries to exclude warm-up, halftime and post-game. A half can contain both
live play and stoppages. Keep out-of-play verdicts distinct from an obscured or unseen ball during
play. Confirm the restart type, first live frame and re-entry position before scoring a restart.
Pass reviewed global release frames to `run_clip` through `restart_frames`. Each boundary
opens an independent track and bounds backward repair. Camera scores still include the
previous path. A throw called back by the official supplies no restart boundary.

During play, score one published path against the visible annotations. Count wrong identities,
unresolved frames and how long it takes to return to the real ball after a miss. Record camera
coverage separately. Check continuity across short occlusions and player contact. For a verified
restart, start a new path with no carried velocity or distance penalty from the old ball location.
Measure the elapsed time to the first correct pick on the new play and count any claims assigned
across the stoppage. A tracker search by itself does not establish that play stopped.

On Fairport 47792–48178, trace the two leading full-field proposals independently with the same
Hare model and source frames before testing a live selector. Compare both seeds with the existing
restart ranking and timestamped handoff. This tests wrong initial acquisition during a half; the
window has no verified match restart. Use the second-half Pittsford injury pause to test retaining
a stationary camera cue without declaring a live path or assuming the ball will re-enter at a
different position. The owner confirmed that the ball stays visible and stationary in this clip.

For the Cleveland evaluation-only throw-in, the ball is unseen after going out behind the camera.
The thrower's visible carry precedes the release by several seconds. Use the reviewed release to
test whether an independent track tolerates the first airborne displacement, and compare the
same candidates with pitch-relative gating and one frame of wider coverage at the release.
Score recovery through the following play, with no extra credit for points assigned during the
carry. Keep decisions about development variants separate from this evaluation clip.

### Time- and scale-dependent crop gate

Normal Hare tracking uses the elapsed presentation time and the expected ball size at the
prediction. A full-field search also provides an observed box size at its chosen point. Give
that measurement more weight near acquisition when it indicates a larger apparent ball than
the ground-plane estimate, then fade its influence as the track moves on. This matters for a
close ball at hand height. The detected location still has to lie within the crop Hare searched.
An equally fast ball farther from the camera spans fewer pixels per frame. When a nearby ball
outpaces the crop, assess crop coverage separately from rejected detections.

Test one local Detector B tile covering twice the usual source width when a strong candidate near
the Hare crop edge fails the reach check. Match the measured ball to the last supported position
before applying the size. Use the new local path to confirm the correction across frames. Keep the
full-field search cadence and score false corrections near players and the cost of the extra tile.

Allow more displacement while motion is unestablished. Once Hare has a rate estimate, use it
for prediction and tighten the position check around that prediction. If the strongest peak
cannot plausibly continue the track, consider lower eligible peaks within the same crop.
Compare against the archived fixed-radius reference on matched footage. Keep correctly
identified forward claims, final repairs, in-frame coverage, and search cost visible separately.

### Sideline recheck

The opt-in `w20_restart_timed_sideline_recheck` follows a second candidate when the incumbent's
recent observed positions are predominantly outside the field outline. Missed frames do not vote
on the position. The second path needs three strong, coherent recent observations near the field.
Each of those observations must be distinct from any incumbent pick on the same frame.
Measure its movement across the complete coherent window to give a slowly rolling ball time to
travel an apparent diameter. Keep the incumbent answer until this evidence supports a switch.

Try one crop near a full-field proposal within two recheck intervals before repeating the
full-field detector. Clear the saved proposal on a trusted return inside or ordinary handoff.
While the recovered ball has fresh local support near the field, let the ordinary tracker follow
it without repeated sideline probes. Report scored identity and framing alongside scout detector calls,
scout crops, handoff delay and paths retained. In a known stoppage, a visible stationary ball
may still be a camera cue. Score those points separately from live-play identity.

Add the opt-in to `follow.py --variants w20,w20_restart_timed_handoff_repair,w20_restart_timed_sideline_recheck`
with the same practice replay intervals for each arm.

### Corroborated acquisition

`w20_restart_timed_handoff_acquisition_anchor` tests one spatially distinct runner-up after
each ranked full-field acquisition. The ordinary opening remains the output while the runner-up
earns support. Promotion needs three strong time-consistent observations and at least one local
ball diameter of movement. A recent corroborated path can hold its aim across an occlusion when
the last accepted point agrees with the trusted position. Judge a distant candidate against that
position before changing the path. `w20_restart_timed_handoff_acquisition_sideline` also runs the
sideline recheck when the incumbent stays outside. Compare it with the sideline recheck alone.

The opt-in `w20_restart_timed_handoff_extended_strong_suffix` gives the independent opening
scout a second window to observe separation from players. The incumbent stays in charge during
that window. An accepted scout estimates its rate and revises earlier observations using only a
contiguous run of strong sightings. Compare it with the combined acquisition and sideline arm
and score identity, framing, empty claims and full-field calls together.

The opt-in `w20_restart_timed_handoff_combined_recovery` adds one corroborated full-field
scout when a short observation gap and projected displacement exhaust half the current crop
width. Crop recovery scouts keep the ordinary corroboration window. Compare this arm with
acquisition plus sideline recovery using the same source clock and model checkpoints.

`w20_restart_timed_handoff_local_first_loss` tests a 500 ms wait measured from the last
strong sighting. Look near that point before sweeping the source frame in distance order.
Confirm a local return with consecutive observations. For a more distant candidate, check
reach, direction and measured motion before handing back to normal tracking. Only measured
observations from the confirmed candidate can fill the gap. A reviewed restart starts a new
epoch. Compare against anchored-gap recovery and grade forward delay separately from the
final path and rendered framing.

`w20_restart_timed_handoff_motion_aim_loss` adds a half-rate local aim when the
last-sighting crop misses and the recent measured rate would carry the ball beyond
its local search radius during confirmation. It preserves the same evidence and
sweep rules. Compare it against local-first loss on fast contact, slow retrieval,
and reviewed restarts.

Score live-ball identity and ball-in-frame separately from stationary injury and pre-throw camera
cues. An apparent exit or re-entry from image coordinates can reflect the height of the ball.
Use the reviewed phase boundaries when testing those cases.

`w20_restart_timed_handoff_spare_recovery` tests a confirmed switch away from a stationary
off-field ball. It can use two immediately preceding detections when the replacement briefly
slows during confirmation. Once it switches, it ignores the displaced spot within one apparent
ball diameter while the in-field path has recent support. A supplied phase boundary clears the
suppression. Compare identity, camera coverage, empty-window claims and additional crops with
combined recovery on the same footage.

### 2026-12-30: blind test marks on games nothing is tuned on (rule fixed before any set is drawn)

Drawing: `look_set.py`. 200 looks a game, uniform without replacement over playing time (kickoff up to halftime,
second half up to the end, from the game's hand-set phases or, where there are none, the detector's, said which),
`numpy.random.default_rng(seed)`, seed 20260708 for the locked game and the game's date (yyyymmdd) for the others.
Whole frames in time order, no hint. The older-camera sets are the same with 100 looks.

Counting (no run's measure is computed until the review session says so in writing):

- Counted looks are those where the person clicked the ball. "Not visible" and "out of play" are reported as
  numbers and counted in no share.
- Headline: share of counted looks with the ball inside the picture of the run's camera path at that frame, the
  view rebuilt the way `film_score.py` rebuilds it.
- Beside it: share of counted looks where the ball path is within 3 ball widths of the click (the width is the
  median the person drew on that game).
- Two runs are compared on the same looks: how many one has in the picture and the other has not, both ways.
- These marks are test marks only: never training labels, and nothing is tuned on these games.

## 2026-12-30: was B trained on the balls it is blind at? (rule fixed before the count)

Rows: the M5's list (game, whole-game frame from 0, blind far case or control), records only.

- A row's hand mark is the judged ball mark at that game and frame; its stored action is reported as stored.
- "A box within 2 frames" is any of B_conv's training ball boxes of the same game with a frame no more than
  2 from the row's.
- Ball width: the mark's human size where it has one; else the median native width of B's training boxes of
  the same game and the same near/far class. Which was used is counted.
- Each row falls in one group: a box within 2 frames with its centre within 3 ball widths of the mark; boxes
  within 2 frames but none that close; no box within 2 frames. With several boxes, the nearest counts.
- Reported for cases and controls apart: the three counts, and among the first group the share stored
  "obscured" and the median box width and height, at native size and after the 560 px tile's resize to 512.
- Where a box came from is reported only where the record shows it; else "cannot be shown".

## 2026-12-30: does B find the balls of its own training tiles? (rule fixed before the count)

`own_tiles.py`: the shipped B (`B.onnx` 0207b0c1) on the tiles its builder made (`tiles_link`), every one of the 2,585
training boxes and the 416 validation boxes, each on its own tile. The tiles without a ball are not read.

- The tile is read as the product reads one (`DetrBoxDetector`: resize, normalisation, decode). No merging over
  tiles and no cut of finds to 20: one tile at a time.
- A box is found when a find scoring at least 0.2 has its centre within 3 box widths of the box centre. The best
  score within that distance is reported (every query counts, whatever its score).
- Recall by the box's side at the 512 px input (the builder's 8 px minimum, 7.3 at 512; over it to 10; 10 to 15;
  over 15), by far and near (near: the box centre's height in the whole picture is at least 1000 of 2160, scaled to
  the picture's height, the rule that gave the 200 blind and control rows their side), and by game. Training and
  validation tiles apart. The validation tiles chose the checkpoint.
- The boxes were the builder's inputs: the training augmentation (flip, scales) is not applied.

## 2026-12-30: B on the labels it was not trained on, and B trained again (rules fixed before any measure)

**Hit rate on unused labels** (`label_tiles.py`): the shipped B on the answered far-labeler balls that are on no
held-out or judged game and have no B training box within 2 frames (759 of the 772 listed). Each is read on the one
tile of the product's tile grid that holds it most centrally. Found: a find scoring at least 0.2 with its centre
within 3 ball widths of the label. The width is the builder's (1.2 times the expected diameter, at least 8 px): the
labels have no size of their own. Far and near by the 1000-of-2160 rule, by game; a label outside the searched band
counts as not found and is counted.

**B again** (`b_repro.py`): the command of `005_B_converge` on the same tiles: RF-DETR Small from the same pretrain
file (sha256 d81979a9), 40 epochs, batch 4 with 4 accumulated, learning rate 1e-4 (encoder 1.5e-4), early stop on
validation mAP50-95 with patience 5 and 0.001, the Cleveland validation tiles. rfdetr 1.12.1 and torch 2.14.1 as
on 2026-12-05. Differences, all known before: B had **no seed** (`seed: null`), so none is set and two runs are not
the same; mixed precision is set to fp16, what B's "auto" resolved to on its GTX 1060 (on an RTX 4070 "auto" would
take bf16); no periodic checkpoints are written (disk). The result is the best EMA checkpoint.

- The run on all 2,585 boxes must reproduce the shipped B within noise on the M5's quick measure. If it does not,
  stop: no reference run.
- Three reference runs, each without every tile (with and without a ball) of one game: Fairport 05.28 (69 boxes),
  Fairport 05.30 (183), Lakefront 06.07 (560). They wait for the lead's release.

Amended 2026-12-30, before any of these runs started (the lead's decisions):

- Every run of the series has the fixed seed 20261230, recorded in its `training_config.json`. B had none, so the
  reproduction still differs from it in that.
- "Reproduces": on the M5's quick measure, pooled over the three judged games, the reproduction is within 3 points
  of the shipped B on far recall and on near recall, and within 20 % (relative) on false finds per tile.
- The three reference runs are released into the queue behind the reproduction run.
- Models are exported to ONNX on the server as the shipped B was.

## 2026-12-30: B's controls, one 40-epoch run per fold (rule fixed before any measure)

The lead's final design; it replaces the three early-stopped reference runs (`b_repro.py --without`). The
reproduction run is unchanged.

**Training** (`b_fold.py`). Three folds, each exactly its reference's boxes (B's 2,585 without Fairport 05.28,
Fairport 05.30 or Lakefront 06.07), the same pretrain file, seed 20261230, 40 epochs, no early stop. Every epoch's
EMA weights are kept while the fold runs; the unpicked ones are deleted when it ends.

**Why one run gives the 12-05 checkpoint too.** In rfdetr 1.12.1 nothing that B's recipe uses is scaled by the
total epoch count: the "step" schedule holds the rate until `lr_drop` = 100 epochs (`config.py:524`,
`module_model.py:344-353`), warm-up is 0 and steps per epoch are total steps over epochs
(`module_model.py:1742-1751`), drop path is 0 (`trainer.py:367`), the per-batch scale is drawn from the global
step (`module_model.py:852-856`), EMA decay depends on the update count (`ema.py:97-106`). So "ref" is read off
the same run: early stop on validation EMA mAP50-95 (patience 5, 0.001) replayed on the figures, then the highest
figure up to the stop.

**Validation** (`val_tiles.py`, `val_score.py`). Primary: Cleveland 05.09, B's own 416 ball and 416 ball-free
tiles. Also scored, only reported: the unused labels of Cuyahoga 03.21, Western NY Flash 05.30, BU15 06.07 and
Lakefront 06.10 (407 far, 224 near or middle), each on a ball tile and a ball-free tile built by the builder's
rule. Those four games are in training; how many of the balls lie within 30 frames of a training frame of their
game is reported.

- Read as the product reads a tile (resize to 512, the same decode). A find scores at least 0.2; the product's
  merge of finds within 12 px is applied. A ball is found when a find's centre is within 3 box widths of it.
- Far is the upper third of the field polygon's height, near the rest, for both sources (not the 1000-of-2160
  rule of the quick measure). False finds are counted on the ball-free tiles.
- The two sources are also pooled with equal weight.

**Picks**, on Cleveland alone, once among the first 24 epochs (sel24) and once among all 40 (sel40): the highest
far recall among epochs whose near recall is no more than 2 points under ref's and whose false finds are at most
1.10 times ref's (ref's count plus 2 when ref has fewer than 20). Of the epochs within 0.5 point of the best, the
earliest. If none meets both, the best far recall under the near condition alone, marked "cap not met".

## 2026-12-31: what the shipped B sees beside two kinds of training label (rule fixed before the count)

For the small model's shipped training set (selection applied, each sample counted once): the negatives screened by
a machine with no second finder, and the positives that are labels from a reference model. The shipped B reads one
560 px tile centred on the labelled place (clipped inside the stored 768 px window) of the sample's own frame. A
place counts as "found" when B has a find of 0.5 or more (and, separately, 0.2 or more) within 3 expected ball
widths of it (width at least 6 px, from the camera geometry). Counts by game and by depth band. The mined negatives
are left out: they were already refused where B had a find. B was itself trained on several of these games, so its
finds there are not independent evidence. Counts only; nothing is dropped or changed.

## 2026-12-31: arm A2, hard looks among human marks (rule fixed before the counts)

Why: at marks where the fast way missed, the shipped small model mostly had a find on the ball but ranked it low. A2
adds those looks and the finds that outranked the ball there. Design and counts first; no training until the design
is answered.

- **Games:** the training games of the shipped selection that hold human ball positives: Cuyahoga 03.21, Upper 90
  05.10, GUFC 2025.05.13, Chili 05.27, Western NY Flash 05.30, Irondequoit 06.04, BU15 06.07, Hilton 06.08,
  Lakefront away 06.10. No held-out, development, gate or locked test game.
- **Marks:** every human "ball" verdict in the halves that is not doubtful and not on or beside a held frame
  (`mine_finds.marks_of` without thinning). No interpolated looks. A mark is **seen** when the shipped training set
  has a kept ball sample of that game within 8 frames of it, else **unseen**; the two are reported apart.
- **Look:** the shipped small model (`hare.onnx` a8dda930) searches the whole field and 200 px around it; finds are
  merged one per object (`field_score.ranked`), no score cut. The ball's find is the best one within 3 expected ball
  widths (width at least 6 px) of the mark. **Hard:** its rank is 3 or worse, or there is none (counted apart).
- **Added negatives (hard looks only):** the finds above the ball's find, best first, at most 3 a look, left out
  where `mine_finds.refused` says so (the marked ball; B at 0.2 or more within 3 widths or in the 192 px square).
  For looks with the ball in the top two, the finds above it are only counted.
- **Caps:** an episode is a run of hard looks of one game no more than 40 frames apart; at most 3 looks an episode,
  drawn at random (seed 0); at most 100 looks a game. Counts by game and depth band, before and after the caps.
- **Stop:** under about 100 hard looks in all, send the count and go no further. In a look at 40 (stratified by band,
  seen and unseen apart: ball at the target, not visible, cannot tell), more than about a quarter without a ball
  stops the arm and is reported as a label finding.
- **Training, if the design is accepted:** each added positive and negative replaces an ordinary one drawn at random,
  so that samples per epoch, positives per epoch and steps equal the baseline's.

### A2: mining and pass rule (fixed while the search ran, before any count was read)

- **Mining, decided by cost:** if running two same-recipe reruns over the same looks costs no more than about twice the
  shipped-only search and under about 3 hours on the server's card in all, do it and weight each look of the union by
  the share of the three models that missed it (rank three or worse): 1/3, 2/3, 1, the hard-example budget unchanged.
  Otherwise A2 is mined by the shipped model alone.
- Looks with a find on the ball that is outranked and looks with no find on it are counted apart; the second kind gives
  no negatives. Examples of one 60-second block of a half are capped (cap proposed with the counts), and overlapping
  negatives are merged.
- **Pass, three matched pairs** (A2 against its own control at three seeds; only the recipe differs within a pair): all
  three differences in far marks in the top two positive; median and mean at least +10 of 317; at least two of the three
  A2 runs at 256 or more; mean difference positive on at least 3 of 4 judged games; mean near loss at most 5 and the
  qualifying runs at 231 of 262 or more; the mean far difference still positive with the most favourable passage removed.

### A2: the dose, fixed before any training

786 extra positive draws shared over the kept looks by miss share, and every screened negative of the kept outranked
looks; each replaces an ordinary item of its kind (hard_arm.py). One dose. Same trainer and flags as the control.

## 2026-12-31: placing marks of a held game on their frames (rule fixed before matching)

Each mark whose marked picture is stored is matched against the decoded frames within 100 frames of where the record
puts it, by mean squared difference of the whole frame at a quarter scale and, separately, of a 256 px square around
the mark at full scale. A mark is **placed** when both are smallest at the same frame, the next best whole-frame
difference is at least 1.2 times the smallest, and that frame is not at the edge of the search. Otherwise it is
dropped and counted. No model output on the game is read. A mark with no stored picture is not placed by this rule.

## 2026-12-31: marks with no stored picture, checked by eye (rule fixed before looking)

For each marking set with no stored pictures, per game, 20 marks drawn with seed 0 (all if fewer). Each is shown as
a crop around the marked place at the recorded frame and at 8 frames before and after. Recorded as: **on frame** (the
ball is under the mark at the recorded frame), **better on another** (clearly more under the mark at one of the other
two), or **cannot tell**. No model output is read.

Amended before looking: on the one game where no mark in the label file could be picture-matched, 30 marks from its
larger such set and 20 from the other (seed 0), shown at the recorded frame, 1 and 2 frames either side and 8 either
side. Recorded per mark: the frame at which the ball is best under the mark, or cannot tell; and whether the ball is
visibly moving, since only then can a shift of 1 or 2 frames show.
