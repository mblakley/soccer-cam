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
