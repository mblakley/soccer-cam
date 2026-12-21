# Ball geometry, optics and physics: facts, assumptions, what to do next

*2026-12-10. Read this before any work that turns pixels into metres, sizes a ball, prices a
track step, or sets a zone. It records what is measured, what we assume until a test says
otherwise, which older beliefs are dead, and the order of work we recommend. It refines
`BALL_IN_FRAME_DESIGN.md` sections 2.2 item 11, 4.2 and N3. It does not replace them.*

*Sources. Merged PRs #317-#326. PR #325 holds the camera model
(`video_grouper/inference/camera_model.py`) and DECISIONS 2026-12-10 (f). EXP-HYB-02, 04 and 05 are in EXPERIMENTS. EXP-HYB-07 is on branch
`exp/b-measured-ball-boxes`. "Orchestration artifacts" are run outputs kept outside this
repository: calibration run 7, flight fits, attribution tables, the airborne-share count and
Mark's scored labels. No number here was fitted to gate truth.*

**Games.** The calibration ran on seven games:

- Dahua: RNYFC 2024.05.01, NY Rush 2024.05.10 and Chili 2024.06.20.
- Reolink: Fairport 05.28, Fairport 05.30, Western NY Flash 05.30 and Lakefront SC Sullivan
  06.06 (all 2026).

Attribution, flights and framing use Fairport 05.28 and 05.30 only.

**Pixels in G1-G5.** The ray model's residuals are angles times pixels per radian. At the frame's
top and bottom edges they read up to about 10% (Reolink) and 30% (Dahua) under true pixels. The
homography's residuals are true pixels (DECISIONS 2026-12-10 (f)). All residuals are medians
unless a p90 is given.

---

## 1. Facts

### 1.1 Geometry and optics

| # | Fact | Source |
|---|---|---|
| G1 | The flat homography misses held-out painted-line points by **69-112 px** (median per game) and 94-667 px (p90). This is the framer's geometry today: `world_geometry.build_field_geometry`, which maps the 10 outline points to a rectangle of the game's size (95 × 60 m for every game before DECISIONS 2026-12-10, "Field size per game", #329). | PR #325; calibration run 7 |
| G2 | The ideal two-half panorama projection with a per-game fitted pose misses the same points by **2.1-4.2 px** median and 5.4-9.9 px p90. This holds on all 7 games. | same |
| G3 | **Far touchline under the ideal model.** The median is 1.0-5.0 px on Fairport 05.30, WNY Flash and Lakefront (165-358 points each); the tail is long (05.30's p90 is 64 px). On RNYFC it is within 2.1 px, but that pose is implausible (G8). It is off on Chili (15 px), NY Rush (43 px) and Fairport 05.28 (130 px, only 5 far points). The flat homography is off by 21-396 px on the far line. | same |
| G4 | **The "60 px far-line error" comes from the flat homography, not the lens.** On Fairport 05.30 the far line is off by 51 px flat and 5 px ideal. PR #325 also reports two checks: the outline's far vertices lie within 16 px of the fitted far line (one corner is at 56 px), and a homography through those corners runs up to 50 px below the curved far line in mid-field. These two checks are PR #325's report and were not re-derived here from a saved artifact. | same |
| G5 | **Fitted lens distortion.** A lens fitted on the *other* games of the same camera model is worse than the ideal panorama on held-out lines on all 7 games: Reolink by 0.04-0.98 px, Dahua by 0.37-1.69 px. A lens fitted on the game itself has a better median on 6 of 7, by 0.06-1.37 px (the largest gain is on RNYFC, whose pose is implausible), but a worse p90 on 4 of 7. Held-out points were assigned to lines under the ideal model, which biases this comparison towards it (PR #325's caveat). A shared lens per camera model is not supported. A per-unit lens is not ruled out. | same |
| G6 | **Lens geometry.** Both camera models are two stitched lenses. Each camera model has its own lens geometry (Mark: "The dahua camera lens geometry is different than reolink's"). | DECISIONS 2026-12-10 (d); PR #325 |
| G7 | **Painted lines fix the field's shape only up to scale.** Run 7 sets the scale with a declared 60 m width. Length is bounded at 1.2-2.3 widths (72-138 m), and the fit sits at a bound on 5 of 7 games: Chili and 05.28 at 72 m; NY Rush, WNY Flash and Lakefront at 138 m. | same |
| G8 | **Fitted camera heights** (run 7, in units of that declared width): 1.3, 2.2, 2.9, 2.9 and 3.2 m on NY Rush, WNY Flash, 05.28, Lakefront and 05.30. Chili gives **9.5 m**. RNYFC gives **28 m**, a pose placed inside the field with the near line out of view, so it is not trusted. Mark: "normally 12 - 16ft up" (3.7-4.9 m). No game lands inside that range. | same |
| G9 | **Gravity.** Eleven ball flights were confirmed by eye on Fairport 05.30 (7 in the first half, 4 in the second). A gravity grid through the 05.30 run-7 pose found the best fit at an apparent g of **2.5-6 m/s²**, with 9.81 clearly worse on 8 of the 11, with or without the ball-size term. Only a one-line summary of this grid exists; its output was not saved. A separate fit at 9.81 with physical limits (launch height 0-2.5 m, never below the grass, speed ≤ 40 m/s) used an earlier pose of 05.30, at almost the same height (3.20 against 3.23 m). In it, a ground roll fits 5 of the 11 better, and only 3 of 11 pass the flight test (3 of 7 first-half, 0 of 4 second-half; 2 of 7 without the size term). | PR #325; orchestration artifacts (flight fits, clip-loop worker log) |
| G10 | **First N3 pilot** (Fairport 05.30 only): a joint fit of the lines and the 7 first-half flights at g = 9.81. The camera height rises from 3.2 to 4.2 m, inside Mark's range, and the held-out line error stays at 4.2 px. But the width runs to its 80 m bound and the length to 154 m, which is not a plausible field, so the result is not certified. On the 4 unseen second-half flights, the airborne fit beats the ground fit on the same 2 before and after, and its error falls on 3. | orchestration artifacts (`n3_scale`) |
| G11 | **Vertical mapping.** A tangent vertical mapping in place of the angle-linear one fits Fairport 05.30's held-out lines at 3.5 px against 4.2 px. With it the camera height is 2.1 m and the length sits at its 72 m bound. Joined with the flights, the width again runs to its 80 m bound. This is one game: a lead, not a result. | same |
| G12 | **Field size is per game.** Mark: "The field is NOT a fixed size, and varies for different venues, ages, etc". U13 and older play on full 11v11 fields. Hilton (June 2026) and several 2026 Flash games were played on American football fields. | PR #325 (design constraint 21) |

### 1.2 Detection and training labels

| # | Fact | Source |
|---|---|---|
| D1 | **Detector B's training boxes are synthesized.** Each box is a square of side max(8 px, 1.2 × the flat-homography expected ground diameter), centred on the label's position. That position is either a human click or a reference-model position that a person reviewed. No training label yet carries a human-set size; far-label takes one from PR #326. Across B's training set, box side / expected diameter has a median of 1.200. | EXP-HYB-07; orchestration artifacts (airborne share) |
| D2 | **Measured size against synthesized size.** Measured from the image around 2,213 labels (code 48e7d235), 1,023 could be measured (46%). Measured / synthesized has quartiles **0.79 / 1.07 / 1.66**. 31% of the measured balls are over 1.5× and 21% are under 0.75×. The median is **1.27 inside the outline** and **0.84 above its far edge**, and 0.86 on Cleveland 05.09, B's validation game. By eye, about 40 of 48 measurements fitted the ball. An earlier pass over all 2,585 train labels (measure sha256 0d1d4698) agrees: 46% measured, median 1.11, 1.31 inside and 0.85 above. The error is a per-label scatter that depends on where the ball is, not one scale factor. **Places on the ray model** (EXP-RAY-01's D2 re-tag; 140 measured labels on the three Reolink games with a run-7 pose, 05.28, 05.30 and WNY 05.30): measured / synthesized is 1.37 inside the outline and 0.88 above its far edge by the flat place. By the ray place it is 1.36 inside the field (123), 1.17 within 4 m out (2), 1.03 more than 4 m out (12) and 1.12 with no ground point (3). On these 17 labels off the field, the ratio does not fall the way the flat "above" cell does, but 17 is too few to settle it. Measured / ray-expected (ball on the ground) is 0.70 inside the field, and depends on size: 1.16 under 8 px (3), 1.05 at 8-14 px (28), 0.68 at 14 px or more (92). | EXP-HYB-07; orchestration artifacts |
| D3 | **B's own box sizes reproduce its training rule.** On clear-ground rows of 05.28 and 05.30, B's box over the expected diameter is 1.22 at ≥ 14 px, 1.27 at 9-14 px, 1.38 at 6-9 px and 1.62 below 6 px. These medians (15-41 rows per band) are what the 1.2× rule plus the 8 px floor would give. B's box was never compared row by row with a measured size, so until it is, treat the box as carrying no size information of its own. | orchestration artifacts (phase tables) |
| D4 | **High balls in B's training labels.** 185 of B's 2,585 training labels (7.2%) sit at least 10 expected diameters above the outline's far edge. Their boxes have a median of 8 px: at ≥ 20 diameters the p10-p90 range is all 8 px, and at 10-20 diameters the p90 is 11.8 px. In the 7 confirmed 05.30 flights, 15 of the 34 in-air rows are that high. | orchestration artifacts (airborne share) |
| D5 | **B loses confidence in the air.** B scores the 7 confirmed 05.30 flights 0.07-0.44 while the ball is in the air. Only one near header reaches 0.5-0.8. So mining flights from B's strong rows finds almost none. | orchestration artifacts (worker log) |
| D6 | **B's train split.** It holds 16 games, among them Hilton 06.08 (frozen), Pittsford 06.01 (validation) and Fairport 05.30 and 05.28. It also holds RNYFC 05.01, NY Rush 05.10, Chili 06.20, WNY Flash 05.30, Upper 90 05.10 and BU15 06.07. Its validation split is Cleveland 05.09 alone. Any reading of B's rows on these games is a reading on training data. | EXP-HYB-07 branch DECISIONS; airborne share |
| D7 | **Person boxes on far players.** The person model on the whole panorama boxes 11 of 96 far players. On four 2560 px tiles resized to 1280 it boxes 81 of 96. The tiles add 0.22 s a frame on the 4070; the estimated total on the 1060 is 0.26 s a frame, against 0.057 s for the full-frame pass alone. | EXP-HYB-04, PR #320 |
| D8 | **Crop verifier.** Re-scoring B's candidates with a crop verifier more than halves the decoy share, but it also lowers the real far ball's scores, and the track hit falls from 133 to 126-127 of 190. Not kept. | EXP-HYB-05, PR #322 |

### 1.3 Where frames are lost

Fairport 05.28 and 05.30 have 298 human-set ball rows; the step-1 framer settings were used.
L2 and L3 now give the ray model's cells (EXP-RAY-01): each game's run-7 pose on the ideal
panorama, in metres of the declared 60 m width (scale not certified). The flat-homography cells
moved 243 of the 298 rows (82%), so they are kept below only for comparison. L1 and L4 have no
world-space cells.

| # | Fact | Source |
|---|---|---|
| L1 | **97 misses (33%).** Detection accounts for 63: no candidate 27, a weak one 8, outscored 28. Tracking accounts for 27 and framing for 7. | orchestration artifacts (attribution tables) |
| L2 | **Miss rate by place, on the ray model.** Far third 19/33 (58%); middle third 8/26; near third 8/149 (5%); outside the field or no ground point 62/90 (69%). Expected size on the ground under 9 px: 57/83 (69%). Along the field: left third 2/63, centre 13/92, right third 20/53 (38%). Above the outline's far edge in the image: 40 of 42 missed (an image cell, unchanged). On the ray those 42 balls sit inside the field (9), within 4 m of a line (6), 4-10 m out (3), more than 10 m out (17), or have no ground point (7). So "above the far edge" is not "off the field": it mixes far-touchline balls, balls in the air and balls the outline places wrongly. Mark, of those balls: "Yes, you're seeing throw-ins". Three crops showed 1 throw-in and 2 balls in the air. Flat cells, recomputed from the same rows for comparison: far third 28/50, near third 7/108, under 9 px 72/126, right third 24/78, left third 14/92. | EXP-RAY-01; DECISIONS 2026-12-10 (d) |
| L3 | **Miss rate by phase, on the ray model** (the proxy rules unchanged, fed ray ground points, sizes and feet). Flying 46/89, out of play or restart 15/41, keeper 3/5, rolling 19/69, possession 14/94. Half the rows (153 of 298) change phase. Most move from out of play (46) or rolling (27) to flying: on the ray their ground points lie far past a line or move faster than any ball rolls, which is what a ball off the plane does. These are still proxies; none is checked by eye. Flat tags, for comparison: out of play 41/104, flying 13/14, keeper 8/15, rolling 27/93, possession 8/72. | EXP-RAY-01 |
| L4 | **Framing misses.** All 7 are in the lower half of the image. 6 sit at the panorama's side edges, and 6 are 20-35 m from the camera by size. | attribution tables |

### 1.4 Framing

| # | Fact | Source |
|---|---|---|
| R1 | **The old camera stays wide.** On the fresh 05.28 clip (28 ball rows labelled by Mark) the old full-game camera kept the ball in frame 28 of 28 times. It stays wide (median 62.7°) and reverses its pan 59.6 times a minute. The new planner reverses 3.7-6.6 times a minute at 36.5-44.0° across both scored sets. The gap is reliability, not smoothness. | orchestration artifacts (Mark's labels, scored); STATUS 2026-12-10 |
| R2 | **The tuned track settings do not transfer.** Settings tuned on 05.30 (miss 3.2, speed sigma 12 m/s, lonely 0) score 24 of 28 on that clip, against 26 for the step-1 settings and 28 for the old camera. Against the old camera they win 0 rows and lose 4 (exact sign test p = 0.125). At the 0.10 margin a tighter far lens costs in-frame rows: 22 against 23 on the fresh clip, and 10 against 12 on the 05.30 losses set. | same; EXP-HYB-02 follow-up |

---

## 2. Assumptions (we build on these until a test says otherwise)

- **A1. Lens.** For each camera model, the camera's own two-half panorama projection is the
  lens model. Any distortion beyond it is below what held-out lines can show, about 1-2 px (G2,
  G5). Re-test per camera model as games are added. A per-unit lens stays open (G5).
- **A2. Unknowns per game.** Each game has its own camera position, height and rotation, and
  its own field length and width. Nothing is fixed across games.
  - Priors: height 3.7-4.9 m (soft, with a wide tail); field size by age group and venue type
    (11v11 from U13).
  - Football fields: only the soccer lines are fitted.
- **A3. Scale.** Painted lines set the shape and gravity sets the scale.
  - If the flights' apparent g really spreads from 2.5 to 6 (G9), one scale factor may not
    explain it. The per-flight values were not saved, so this is not yet tested.
  - So before trusting a scale from flights, rule out two cheaper causes: the flights' time
    base (frame times against the assumed frame rate) and the vertical mapping (G11).
- **A4. Ball size.** The ball is a sphere of known size. We assume size 5 (22 cm) from U13 and
  size 4 (about 20.5 cm) for younger teams; these are standard ball sizes, not measured here.
  Each game's age group now sets it in the framer (DECISIONS 2026-12-10, "Field size per game", #329).
  - The code assumes 0.22 m everywhere but the framer (`world_geometry.SOCCER_BALL_DIAMETER_M`).
  - Apparent diameter gives range along the viewing ray. It is weighed, never used as a gate.
  - Measured size against the ray model's expected size depends on the size itself (D2: 1.16,
    1.05 and 0.68 under 8, at 8-14 and from 14 px). So the bias is not one scale error, and
    size cannot yet check the scale.
- **A5. Where the ball can be.** The ball lives in a dome over the field and an apron around
  it. It is rolling, flying, held by a keeper or player, or out of play and being fetched.
  - Its position is the ray plus a range, not the ground plane.
  - The outline is evidence, never a filter (design R4, constraint 15).
  - **Near and far sides differ (Mark, 2026-12-19).** Beyond the near touchline the camera sees balls lying on the
    ground out of bounds. Beyond the far touchline it generally does not. So a ball seen above (outside) the far
    outline is **in the air**, and ground-position size and speed do not apply to it.
  - This gives a lower bound on airborne balls: one in flight can also project inside the outline.
  - Seen in the human labels of 2026 games: 160 of 519 on Lakefront 06.07 are above the far edge. On Irondequoit
    06.15, 84 of 219 labels in dense clips are outside the outline but not above the far edge; Mark checked them,
    and all are balls out of bounds (the outline is correct).
- **A6. Zone priors.** Behaviour depends on where the ball is: boxes, corners, touchline bands
  and thirds. Zone priors are used only as far as they help find and follow the ball. Event
  classification is a later project.
- **A7. Far detection.** Far-side detection is weak partly because of the labels (D1-D5), not
  only the pixels. Correct sizes and airborne examples should raise it. Not yet tested for the
  smallest balls: EXP-HYB-07's resized boxes keep the 8 px floor, so no box below it could
  shrink (arms at code 48e7d235).
- **A8. Size evidence.** B's box is not a size measurement (D3). Size evidence comes from the
  image (EXP-HYB-07's measure, the human size in far-label, PR #326) or from the ray model's
  expected size. It never comes from B's box.

---

## 3. Superseded (do not use; mark it wherever it still appears)

| Belief or mechanism | Where it lives | Replaced by | Why |
|---|---|---|---|
| A fixed 95 × 60 m field | `world_geometry.DEFAULT_FIELD_*`; design 4.2 before PR #325. Gone from the framer and the calibration (DECISIONS 2026-12-10, "Field size per game", #329); still the default of the product's ball selection and some training tools | Length and width per game, with priors | G7, G12 |
| The flat homography for anything metric: speed, in/out, expected size, zones, box synthesis | `build_field_geometry` and every consumer | The ray camera model with a certified per-game pose | G1-G4 |
| Synthesized box sizes; "box size doesn't matter" | B's tiles, the near detector's round-5 rows | Image-measured or human sizes | D1-D3; EXP-HYB-07 |
| B's box size used as a size signal | size calibration, attribution's size ratios | A8 | D3 |
| Ground-metre speed costs, and linear ground interpolation across airborne gaps | `clip_framer` track (`image_to_world` steps, world-space gap fill). Since 2026-12-21 a gap whose candidates show a flight gets a gravity arc above the fill (DECISIONS 2026-12-21 (b), EXP-ARC-01); the speed costs remain | The state model in Next 5 | DECISIONS 2026-12-10 (d); G9 |
| The hard size router (`NEAR_PX = 14` on the flat-homography expected size) | `clip_framer` | Size weighed as range evidence | A4, D2 |
| Any filter that drops candidates outside the outline | anywhere | Evidence only (R4) | L2: 95% of balls above the far edge are missed |
| Track costs tuned on Fairport 05.30 | EXP-HYB-02 follow-up | No further ground-plane tuning | R2 |
| Generalization claims from B's rows on any game in D6 | EXP-HYB-01/02/05, attribution | Re-read as a ceiling | D6 |
| "No per-camera models" and one canonical field frame via the homography | `PERSPECTIVE_NORMALIZED_DETECTOR.md` | Lens and image-space layers kept per camera model | G1, G6 |
| A homography-projected 22 cm ball as an "exact" expected size | EXPERIMENTS (July 2026), `NONUNIFORM_WARP_DESIGN.md` | Ray-model expected size on a certified pose | G1, D2 |

---

## 4. Next (in order; each step is measured before the next one depends on it)

1. **Settle the metric scale on one game (Fairport 05.30) before building anything metric.**
   G9-G11 show that the lines alone do not fix the scale, and that flights at 9.81 push the
   field past a plausible size. Check the cheap causes first:
   - the flight frames' presentation times against the assumed frame rate;
   - angle-linear against tangent vertical mapping, on held-out lines.

   Then refit the width, length and height jointly with the flights. Pass: held-out lines
   ≤ 5 px; the 4 unseen flights fit g = 9.81 within ±10%; the height lies in 3.7-4.9 m; the
   field is plausible for the age group. If 05.30 cannot pass, stop and report; do not spread
   the fit to other games.
2. **Certify geometry per game** with the same pass rule.
   - First fix the far-line extraction on Chili, NY Rush and 05.28 (G3).
   - Record each game's venue type.
   - Nothing metric ships on an uncertified game. An uncertified game runs on image-space
     evidence only.
3. **Replace the flat homography everywhere with the one camera module** (PR #325's
   `camera_model.py`). This covers the framer, attribution, expected size, the box builders
   and the zones. Image-space layers (heatmaps, size bands) stay per camera model.
   - The 05.28 and 05.30 attribution is re-tagged on the ray model (EXP-RAY-01, section 1.3).
   - Hypothesis, not measured: on ray ground metres alone, a ball off the plane would jump
     faster than the speed cap and lose its links, so ray geometry enters the tracker with an
     off-plane state (step 5). The first such slice, EXP-RAY-02, failed: it lost 4-12 tracked
     rows inside the outline. EXP-RAY-04 found the ray ground metres alone the costliest part:
     of the 14 inside rows the slice loses on control and B, 8 are first lost there and 6 at
     the dome or touchline step. The ray model
     reads about 2x the flat metres per pixel inside the outline, against speed constants set
     on flat metres. Tightening the off-plane bound left as many inside rows lost.
4. **Read EXP-HYB-07 and act on it.** If the re-sized arm wins, measured boxes replace the
   synthesized ones in every builder.
   - Then add mined flights as airborne training examples, once step 2 certifies their game.
   - This is the largest expected detection gain, because 63 of the 97 misses are detection
     (L1, D1-D5).
5. **A tracker state model on ray geometry.** The states are ground, air, held, keeper and out
   of play. EXP-RAY-02's ground or off-plane split, dome link bound and touchline-restart
   prior failed as built. Its inside-row cost comes mostly from the ray ground metres
   (EXP-RAY-04), so the speed cost and cap in ray metres, or the game's certified scale, come
   first.
   - Flights are ballistic, and restarts start from known places.
   - Size is weighed as range evidence.
   - The tiled person rows (D7) are evidence.
   - No more tuning of ground-plane costs.
6. **Planner.** Widen or hold when the state is uncertain (restarts, a lost ball), and lead
   flights to their landing. Keep today's smoothness: it already beats the old camera (R1), and
   the gap is reliability.
7. **Then the clip ladder.** A fresh clip goes to Mark to label, and is re-scored with the
   standard table and a provenance block.

**Not doing:** more ground-plane cost sweeps, crop verifiers (D8), event detection, fixed
field sizes, and any fitted lens distortion until one wins on held-out lines with points
assigned independently of either model.
