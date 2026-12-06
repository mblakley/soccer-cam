# Ball-in-frame system design

*Draft 3, 2026-12-06. Reconciled with an independent second design (section 10) and revised
after an independent review of draft 2 (section 11 lists what changed). Design only: no code,
no model, no gate arm is changed by this document.
Code references are to `origin/main` at 62aea207 unless a branch is named.*

*Where the cited records live. Entries up to July 2026 are in this branch's DECISIONS and
EXPERIMENTS. The December 2026 ball-gate entries (the release gate and pass rule in DECISIONS
2026-12-04 and 2026-12-05; EXP-BALL-75, 79 and 80; EXP-DEV-1 and 5; EXP-MASK-1; EXP-FIELD-1;
EXP-GATE-SPC-CHECK) are on `origin/fix/gate-verdict-binding` and reach main with that work.*

## Summary

- **Objective.** Broadcast-style footage that follows the ball smoothly and continuously. The
  release metric is the share of active-play frames with the real ball inside the rendered
  frame (pass at 0.90 pooled over the three gate games). Smoothness, framing tightness and
  showing at most a little black are required co-metrics with limits declared before use.
- **Where the chain stands.** Detection finds the ball far more often than the camera shows it.
  Selection decides which object the camera follows, and it has no notion of *which object* a
  candidate belongs to. On the fit games the camera is on the ball's candidate but following
  something else in 42 of 102 misses (section 3). On the one gate game scored so far, with an
  arm already known to be invalid, the track sat on a near-static object a median 87 m from
  the ball.
- **What the chain lacks** (section 2): an identity for each ball-like object over time; a
  realistic speed limit; an out-of-play state that restricts where the ball may reappear; any
  player input; any uncertainty passed to the camera; a camera planner that looks ahead.
- **The design** (section 4). Standard practice for this problem, in six parts:
  1. one camera model that follows the lens, used by every stage;
  2. candidates tagged by region, never filtered by the field outline;
  3. every ball-like object tracked as its own short track with a physical motion model
     (ground, air, held or hidden);
  4. one global choice of the game ball's track per half, with a play-state model built on the
     rules of soccer (out over a line, then a restart at a known place);
  5. players as supporting evidence and as the fallback target;
  6. a camera path solved offline for smoothness, with the ball's uncertainty region held
     inside the frame, widening before it ever jumps.
- **First experiments** (section 7), both CPU and with no new code path in the product:
  - E0: a screen on labels that already exist. It orders the work by where the frames are
    lost, costs Mark nothing, and adopts nothing.
  - E0b: a replay of the shipped search with the 60 m re-acquisition cap off. A second,
    independent design found that this cap can lock the track on a distractor, and an
    example was built here on a synthetic clip.
- **How decisions are made** (section 6). On a clean chain only (detector and selector
  trained on human labels). Arms are compared on a working set of about 350 scored frames,
  sized to find steps of +0.08 or more; smaller effects are reported as inconclusive, not
  failed. One frozen finalist is then read once on an untouched confirmation set. Mark's
  labelling: 57 minutes at most for the lists, and nothing before the screen.
- **Second design.** Written without sight of this one. The two agree on the diagnosis and on
  nearly all of the design. Section 10 lists the differences and what was kept.
- **Gate integrity.** Nothing here was fitted to gate truth. Every number that shapes a
  parameter comes from non-gate games, from published measurements or from the Laws of the
  Game (section 8). A design that reaches the gate is a new pre-declared arm.

---

## 1. Objective and hard constraints

Quotes marked *relayed 2026-12-06* reached this design through the Orchestrator on
2026-12-06. They are recorded in DECISIONS 2026-12-06, in the same change as this document.

| # | Constraint | Mark's words | Source |
|---|---|---|---|
| 1 | The product goal | "The goal is to be able to have broadcast style footage that smoothly follows the ball continuously" | relayed 2026-12-06 |
| 2 | In-frame decides | "in the end, I really don't care exactly where the ball is, as long as it is within the frame that we render." | DECISIONS 2026-12-05 (d) |
| 3 | Release bar | The ball stays in the rendered frame at least 90% of active play, pooled point estimate over the three gate games | DECISIONS 2026-12-04, 2026-12-05 |
| 4 | Physics and continuity | "the ball can't teleport, it follows physics, it is probably close to the cluster of players" | relayed 2026-12-06 |
| 5 | Frame-to-frame continuity | "It's important to have continuity over time - each new frame is preceded by the ball location(and framing) of the previous frame" | relayed 2026-12-06 |
| 6 | The motion model | "Physics plays a big part in this - the ball can be kicked hard and travel quickly, but there's probably a max speed. The geometry of the field determines how quickly the ball can move across a 2D space. Gravity determines how the ball falls out of the air." | relayed 2026-12-06 |
| 7 | What the priors are for | "The other constraints (physics, field outline, rules of soccer affecting what happens when the ball goes out of bounds) and documented experiments are to provide the best chance of reaching the goal and not being distracted by things that are actively detracting from it" | relayed 2026-12-06 |
| 8 | The ball leaves the outline | "Those balls are outside of the field outline because the ball was kicked out of bounds" and "it's the game ball, it is just coming out of bounds, or coming back in (throw in or corner kick or goal kick)" | relayed 2026-12-06; EXP-GATE-SPC-CHECK |
| 9 | The failure to design out | "it looks like you keyed in on a ball that was outside the field, and not near where the ball was around previously." | relayed 2026-12-06 |
| 10 | Standard first | "I prefer a standard, best practice design, but if you come up with something novel to try, go ahead!" | relayed 2026-12-06 |
| 11 | Clean provenance | Nothing is trained on another model's outputs; every target traces to a person's verdict | DECISIONS 2026-12-05, 2026-12-05 (g) |
| 12 | Ship requirement | "Ideally I want to be able to run on a laptop without a dedicated GPU, or a phone/tablet from the past 3 years, and have it process 90 minutes of video 'overnight'." | DECISIONS 2026-12-04 |
| 13 | One path | "ONE PATH THROUGH OUR HOMEGROWN CODE"; the planner owns all camera intelligence and the renderer only executes | DECISIONS 2026-07-10; STATUS 2026-07-09 |
| 14 | Labelling budget | Mark's clicks are the scarcest resource: every ask names its consumer and its cost | DECISIONS 2026-07-23 (e) |

**Derived requirements.**

- **R1.** The ball estimate at each frame is conditioned on the previous frame's estimate:
  position, velocity, uncertainty and play state (constraint 5).
- **R2.** No step of the ball estimate exceeds what physics allows for its state (4, 6).
- **R3.** A candidate far from the predicted position wins only on strong, sustained evidence
  (5, 9).
- **R4.** The field outline is evidence, never a hard filter. The game ball leaves it at every
  throw-in, corner and goal kick (8).
- **R5.** A ball that was never in play has no path from the game ball and is never followed
  (7, 9).
- **R6.** The framing changes only incrementally from the previous frame, within rate and
  acceleration limits (1, 5).
- **R7.** When the ball's position is uncertain the view widens or holds. It does not jump (1).
- **R8.** The output shows at most a little of the area outside the panorama: 5% of the frame
  or less. Mark chose "Allow a little black" over none (relayed 2026-12-06).
- **R9.** Selection and planning stay cheap on a laptop CPU. Today they take 0.03 h per game
  (EXP-DEV-5), and anything added states its cost (12).

---

## 2. The chain today

`homegrown` preset (`video_grouper/pipeline/presets.py:45-127`):
`stitch_correct → field_detect → phase_detect → ball_detect → ball_select → plan_camera → render`.

### 2.1 Stage by stage

| Stage | What it does | Field outline | Motion and physics | Continuity | Players |
|---|---|---|---|---|---|
| `ball_detect`, heatmap model (`inference/ball_detector.py`) | Top 24 heatmap peaks per sampled frame, every 4th frame (`steps/ball_detect.py:93-94`) | The input is masked to the outline, with the far side lifted 400 px (`ball_detector.py:531-538`; `ball_detect.py:101,106`) | None | None (three stacked frames feed the net) | None |
| `ball_detect`, box model B (`inference/detr_detector.py` on `origin/fix/gate-verdict-binding`) | 560 px tiles over a band, top 20 after merging (`:29-36`, `:166-185`) | The band is the outline's **bounding rectangle** plus 160 px above, 60 below and 40 at the sides (`:31-33`, `:41-48`). No test against the outline itself | None | None | None |
| Selector net (`inference/ball_selector.py`) | Scores each candidate from per-frame context: P(candidate), P(no ball) | `infield`, a signed pixel distance, is one learned input (`:42`) | Nearest-candidate distance at t±1 and t±2 (`:45-48`) | None by design: "NO track-history kinematics" (`:13-16`) | None. `dens_5m` counts ball candidates (`:49`) |
| Path search (`inference/ball_tracker.py::rerank`, called at `steps/ball_select.py:249-256`) | One best path through the candidates, with a miss state | Used only once the track is lost: an exit toward a line pins re-entry near the crossing or a restart spot (`:630-666`, `:691-698`). The eligibility gate for off-field candidates exists and is off (`:127`) | A step is priced `(d / allow)²` with `allow = 2.5 m × frames + noise`, and forbidden only beyond 3× `allow` (`:116`, `:754-762`) | First order: it compares positions, not velocities. A stationary pick costs nothing to keep | `action_density_prior` exists (`:304`) and is not called by `ball_select` |
| Smoother (`ball_tracker.py::kalman_smooth`, `:379-442`) | Constant-velocity Kalman smoother over the chosen path | None | One model for every situation. An aerial bridge can run before it (`ball_select.py:257`); it is off by default (`ball_tracker.py:186`) | Fills every frame inside the track span with a position (`ball_select.py:258-261`), except across a break of more than 24 source frames in the sampled grid, which stays empty (`camera_planner.py::upsample_track`) | None |
| `plan_camera` (`inference/camera_planner.py`) | Follows the trajectory with a causal smoothing filter, a velocity lead and a zoom curve that widens with ball speed, with field depth and when the ball stands still (`:102-158`) | Only to read field depth for zoom (`steps/plan_camera.py:44-57`) | None | Each frame starts from the previous camera state, but nothing limits speed or acceleration | None |
| `render` (`steps/render.py::_frame_view`, `:395-448`) | Executes the command; clamps the view centre | The pan clamp is the outline's lateral extent plus 8° (`:499-504`) | None | None | None |

### 2.2 What that adds up to

1. **Nothing knows which object a candidate is.** Every stage works on per-frame points. The
   path search can prefer a nearby candidate, but it cannot say "this is the same object that
   has been lying there for two minutes".
2. **Standing still is the cheapest thing a track can do.** A zero-length step costs 0, and
   leaving costs 0.6 each way through the miss state (`ball_tracker.py:218`). The module's own
   header warns that smoothness alone rewards static objects (`:11-17`). The only counterweight
   is the static-persistence penalty: at most 2.0, scaled by the share of the clip in which
   that 2 m cell holds a candidate (`:268-283`, `:577-580`). A ball that sits somewhere for a
   few minutes earns a small part of it.
3. **The speed limit is not a youth-soccer limit.** 2.5 m per source frame at 19.47 fps is
   48.7 m/s (175 km/h). The hard cut is three times that, about 146 m/s, before the noise
   allowance is added on top. Section 4.4 compares this with measured kick speeds.
4. **A lost track cannot return across the field.** Re-acquisition farther than
   `min(2.5 m × frames + 8 m, 60 m)` from where the track was lost is forbidden unless it lands
   in an out-of-bounds or aerial cone (`:723-752`). That is right when the track was on the
   ball. When the track was on a distractor more than 60 m from the ball, the same rule blocks
   the way back. The second design found this independently. An example was built here: a
   synthetic clip through the shipped `rerank` with `ball_select`'s settings (2026-12-06,
   run inline, script not kept):

   | Setting | Ball (p = .60) first selected |
   |---|---|
   | Shipped; a distractor (p = .30) held 80 m from the ball | After 90 steps on the distractor, once the ball had drifted to 62 m from it |
   | `reacq_cap_max_m = 0`, same clip | At once |
   | Shipped; distractor 40 m from the ball | At once |

   *It shows that the mechanism exists and which way it acts on one constructed clip. It says
   nothing about how often it happens, what removing the cap recovers, or what that costs in
   far swings. E0 counts it on real misses and E0b tests it.*
5. **The box detector looks outside the field.** B's band is a rectangle, so its candidates
   include the areas beside and behind the field, and they compete for the 20 places. The
   heatmap model never saw those areas. EXP-BALL-38 measured what exposing them does to this
   selection stack: in view .915 → .600.
6. **The out-of-play model only nudges.** The pin gives a bonus of 1.5 for re-entry inside the
   cone (`:696-698`). Every other candidate within the 60 m cap stays eligible at the base
   cost. There is no kickoff after a goal and no in-field stoppage. The kickoff anchor is
   implemented (`rerank(anchors=...)`, `:453`) and `ball_select` does not pass it.
7. **Game phases are not used.** `phase_detect` writes `phases_path`; `ball_select` consumes
   only `detections_path` (`steps/ball_select.py:267`), so in the product it tracks through
   warm-up and half-time. The gate runs on human half clips, so it does not see this.
8. **The camera never learns how sure the track is.** `trajectory.json` rows are `[x, y]` or
   `null`. The smoother fills every gap inside the span, so a 20 s coast looks as certain as a
   detection. The planner widens for speed, depth and a standing ball (`camera_planner.py:
   114-131`), and goes to its widest view only on `null` (`:147-155`). It never widens
   because the track is unsure.
9. **The planner is a causal filter in an offline pipeline.** A filter with gain 0.04 to 0.12
   per frame lags a moving target by construction, and it turns a jump in its input into a
   whip-pan. Nothing bounds pan speed or acceleration.
10. **The view can leave the panorama.** The pan clamp applies to the view *centre* and reaches
    ±90° on a wide outline (`render.py:499-504`), and up to 8° above the top edge is allowed on
    purpose (`render.py:109`, `:290-294`). The steward measured black areas with a median of
    16 to 17% of the output on Spencerport (not re-measured here).
11. **Metres come from one flat homography on a curved image.** `world_geometry.py:318` fits a
    homography to the 10 outline points, with the field assumed 95 × 60 m (`:52-53`). The
    renderer treats the source as an equirectangular panorama (`cylindrical_view.py:299-312`).
    Straight field lines are curves in that image. Under the renderer's own model, the
    outline's straight edges miss the true lines by up to 42 px on Fairport 05.30 and 92 px on
    BU15 06.07 (computed here from the two outlines). EXP-MASK-1 saw the same effect at the far
    goal. DECISIONS' current state names ray geometry as the durable fix for a related bug
    class (expected ball size through a curved projection), and that fix is still open.

### 2.3 What already works and stays

The ideas stay: depth-aware measurement noise (EXP-BALL-32), an out-of-bounds state with
restart spots (EXP-BALL-35, 35b), holding near the loss point (EXP-BALL-39), a penalty on
static objects, a listwise selector over each frame's candidates, and the planner/renderer
split. The design keeps each as a term in a fuller model.

Two things about them are stated plainly, because they bound what may be reused:

- **Their constants were set on held-out games.** The records above report their gains on
  Spencerport and Irondequoit, and the code says so: the distance bias was "cross-validated
  on both held-out games" and the 60 m ceiling was tuned on Spencerport
  (`ball_tracker.py:134-160`). The shipped search is therefore the fixed historical base
  that new arms are compared with, and nothing more. No constant, prior or threshold of the
  new design is taken from those records. Each is derived again on non-gate games, or
  declared from physics or the Laws of the Game with its source (section 8).
- **Selector v7 is not a human-label component.** Its training labels are a reference
  model's ball track, with a person's labels overriding it where they exist, snapped to the
  nearest detector candidate (`build_selector_labels` without `--human-only`; EXP-BALL-73).
  Most of its targets are therefore another model's output, which constraint 11 forbids,
  and it cannot ship (DECISIONS 2026-12-05). What stays is the selector's form. The
  selector in any deciding chain is one trained only on a person's labels
  (`build_selector_labels --human-only`; EXP-BALL-73 for the heatmap model, EXP-BALL-78 for
  B). Each of its targets is a frame a person labelled. The person's position is moved to
  the nearest candidate in that same frame, at most 2 m away, and the frame is skipped when
  no candidate is that near. So the verdict is the person's and the position is the
  person's to within 2 m; the detector supplies the list to choose from and decides nothing.
  That meets constraint 11 as DECISIONS 2026-12-05 applies it.

---

## 3. Where the misses come from

### 3.1 The gate game scored so far (information only)

B raw + v7 on Spencerport scored 61/176 = 0.347 (EXP-GATE-SPC-CHECK, old scorer). **This arm
was declared invalid before it ran**: v7 expects heatmap-scale scores and B's are about half
that (EXP-BALL-79: .135 in frame on the dense window with raw scores, .850 with the scores
× 1.8). The breakdown is the steward's, read-only, quoted here and not recomputed:

| Class | Frames |
|---|---|
| Selection: a candidate within 60 px of the click, trajectory more than 150 px away | 87 |
| Detection: no candidate within 60 px | 28 |
| Planning: trajectory on the ball, camera elsewhere | 0 |

- The 87 are not teleports. The track's fastest step in the second before each miss has a
  median of 0.07 m per frame, and 3 exceed 1.5 m per frame.
- The track sits on a near-static object a median 86.6 m from the ball (p25 68.9 m).
- 80 of the 176 scored clicks are outside the outline. Mark: those are the game ball out of
  bounds or at a restart.
- Player distance could not be measured: the chain has no person detections.

**What this design takes from it:** the direction only. No threshold or parameter comes from
these frames.

### 3.2 The fit games (non-gate; computed for this design)

The current model + v7 through the product chain at stride 8, on Fairport 05.30 and BU15 06.07,
scored on their 284 human ball labels in active play (EXP-BALL-79's sanity run; outputs read
from `gate/b_arm/` on the server). Four caveats:

- these labels were collected on hard frames, so the levels are not shares of time;
- v7 was trained on both games, and on a reference model's track, not on human labels
  (section 2.3). This chain cannot ship. Its misses are read here as a description of how
  the shipped search fails, and nothing is adopted from them;
- the detector is the heatmap model, not B;
- BU15 was later found to be at a gate game's venue (section 6).

| | Fairport 05.30 | BU15 06.07 |
|---|---|---|
| In frame | 109/141 = .773 | 73/143 = .511 |
| Misses with a candidate within 30 px of the label (selection) | 17 | 25 |
| Misses with none (detection) | 15 | 45 |
| Track-to-ball distance on selection misses, median | 57 m | 47 m |
| Fastest track step in the second before, median | 0.80 m/frame | 0.57 m/frame |
| Selection misses on a near-static track (< 0.1 m/frame) | 0 | 1 |
| Labels outside the outline (more than 30 px) | 42 (26) | 63 (42) |
| In frame, labels inside / outside the outline | 82/99, 27/42 | 46/80, 27/63 |

- **The wrong track here is moving, not parked.** It is about 50 m from the ball and travels
  at 11 to 16 m/s. A rule that only punishes standing still would not have fixed these.
- **Whole trajectories:** the track is near-static (under 1 m in 2 s) for 5 to 8% of active
  play, with 1 to 6 dwells of 10 s or more per half. Track speed has p99 1.5 to 1.7 m/frame
  and exceeds 2.5 m/frame in under 0.1% of steps.
- **A third to nearly half of these labels are outside the outline**, mostly 20 to 90 px
  beyond the far touchline and the end lines. That agrees with constraint 8 on games the gate
  does not use. In-frame share is lower on them (54 of 105 against 128 of 179).
- EXP-BALL-80's review measured the same chain as selection 71, detector 30, planning 1 with
  an 8 m rule. Track context alone would have recovered 2 of those misses, which is why its
  track-feature arms were gated off.

### 3.3 What is not known yet

- B's own miss table with its clean selector (B_selB) on the fit games. It needs B's dense
  candidates there (EXP-BALL-79's item 008c) and EXP-BALL-80's step 0.
- What the wrong tracks are: a parked ball, a ball on the next pitch, a player's head or feet,
  or a path that hops between unrelated peaks. E0 classifies them.
- How many detection misses a correct track would have covered anyway. A detection miss counts
  as out of frame only when the camera was already elsewhere.
- Shares of time. Only time-uniform labels give them (section 6).

### 3.4 Reading

Two different-looking failures (a parked object on one arm, a moving wrong track on another)
have one cause: **the chain chooses among points, and the question is about objects.** Which
object is the game ball is decided by evidence that only exists along a track: where it came
from, whether it was already there while the ball was elsewhere, how it moves, whether players
go to it. The standard remedy is to track the objects first and choose the ball's track second.

---

## 4. The proposed design

### 4.0 Principles

- **One state, carried from frame to frame.** The estimate at frame *t* is a state: play mode,
  position, velocity and their uncertainty, plus the current framing. Frame *t+1* starts from
  the prediction of that state. This is constraint 5 as a model.
- **Recursive model, offline inference.** The pipeline runs after the game, so it may also use
  the frames that follow. Forward filtering and backward smoothing are exact inference in the
  same recursive model. The backward pass never breaks continuity, because every pair of
  consecutive states still has to satisfy the motion model. It only revises which hypothesis
  was right.

  | Part | Causal and recursive | Global over the half |
  |---|---|---|
  | Building each object's track (predict, gate, update) | yes | |
  | Scheduling detection (tracked tiles, backfill) | yes | |
  | Choosing which track is the game ball | | yes |
  | The ball's smoothed position and uncertainty | forward filter | backward smoother |
  | Camera path | step limits between consecutive frames | optimised with look-ahead |

  A causal-only chain cannot recover from a wrong lock until evidence arrives, and a
  causal-only camera always trails the play. Looking ahead is how a broadcast operator leads
  it.
- **Two invariants, checked.** A validator fails the chain (non-zero exit, per CLAUDE.md task
  rule 7) if any consecutive pair of frames breaks either:
  - I1: the ball estimate's step is within the physical bound for its mode;
  - I2: the framing's step is within the rate and acceleration limits, and the view is within
    the black limit (R8).
- **Evidence is priced, not filtered.** The outline, player proximity and size are costs. The
  only hard rules are physics (I1) and the rules of play in section 4.5.

### 4.1 Published practice

A web review was run for this design on 2026-12-06. "Read" says how each source was checked:
**yes** = the paper's own text was re-read for this document; **search** = taken from the
review's reading of the page or abstract and not re-read. Numbers are the papers' own, on
their own data, and are not comparable with this project's metric.

**Ball detection and tracking**

| Source | What it does | Result it reports | What this design takes | Read |
|---|---|---|---|---|
| Tarashima et al., BMVC 2023, arXiv:2311.05237 | Heatmap detector on stacked frames; candidates are gated by a constant-acceleration prediction from the last three positions, then the highest score wins | Soccer F1 88.3 (4 px tolerance, 1920 × 1080); the ablation says the online tracking step "does not contribute" on soccer | A local gate on per-frame points is not enough. This is the shape of today's chain | yes |
| Huang et al., 2019, arXiv:1907.03698; Sun et al., ICPAI 2020; Chen and Wang, MM Asia 2023 | The heatmap family: stacked frames in, heatmaps out; the 2023 version adds a background image and a learned repair of gaps in the track | Tennis and badminton: F1 from 84 (cross-validated) to 98 | Already in use (the heatmap detector). Gap repair is done here by physics, not a learned net | search |
| Ren, Orwell, Jones, Xu, BMVC 2004 | Ball motion as four phases: rolling, flying, in possession, out of play, with a transition graph; a line or a curve per phase | Phase and 3D position from several fixed cameras | The play-state model of section 4.5 and the modes of section 4.4 | yes |
| Ren, Orwell, Jones, "Generating Ball Trajectory in Soccer Video Sequences" | Every moving object is tracked; each track gets a ball likelihood from its speed and how long it has lived; a look-back buffer with hysteresis relabels the past | Ball found on 46 to 48% of frames with no buffer, "nearly 80%" with a 50-frame look-back | Decide "which is the ball" per track with motion evidence, and revise backwards: section 4.5 | yes |
| Maksai, Wang, Fua, CVPR 2016, arXiv:1511.06181 | One global optimisation over ball states (flying, rolling, in possession, not present). Second-order physics per state; "While the ball is in possession of a player, we do not impose any physics-based constraints. Instead, we require the presence of someone nearby." | Several calibrated cameras; better than its baselines on six datasets (reported as curves) | States with per-state physics; a held ball needs a player near it; a not-present state | yes (method), search (results) |
| Vorobev, Prosvetov, Daou, 2025, arXiv:2506.07981 | One broadcast camera. Several hypotheses kept along each detection's viewing ray, with discrete states that include out of the pitch | Position accuracy at 0.5 m of 0.59 against 0.56 for the 2016 method above, at 53 frames per second | The single-camera precedent for depth along the ray in flight and for an out-of-play state. The second design builds on it (section 10) | search |
| Yu et al., IEEE Trans. Multimedia 2006; Yan, Christmas, Kittler, PAMI 2008; Zhou et al., IEEE TMM 2015 | Candidates per frame → short tracks → one best path through a graph of tracks (shortest path or dynamic programming) | About 81% ball-location accuracy on broadcast video (Yu) | The two-level structure of section 4.5: tracks first, one path second | search |
| Zhang, Li, Nevatia, CVPR 2008; Berclaz et al., PAMI 2011; Reid, IEEE TAC 1979 | Data association as min-cost network flow; K shortest paths; multiple hypothesis tracking | The standard formulations | Shortest path is the single-object case. Hypothesis trees are not needed offline | search |
| Metzler and Pagel, MVA 2013 | One static wide camera; motion-based short tracks; fits a line (pass) or a parabola (cross) with a tolerance that grows with time for the neglected drag | 1,343 of 1,428 tracklets found, no false alarms; the fit splits when drag or spin bends the flight | The nearest published camera setup. Motion-based tracks drop parked balls by construction. A growing tolerance for flight | search |
| Van Zandycke and De Vleeschouwer, CVSports 2022, arXiv:2204.00003 | 3D position from the ball's apparent diameter in one calibrated image | 1.6 px diameter error, about 1.8 m of position error | Size is too coarse for depth on a small ball. Height comes from the flight fit | search |
| Cioppa et al., CVSports 2022 (arXiv:2204.06918); Somers et al., CVPRW 2024 (arXiv:2404.11335) | The public soccer tracking benchmarks | No ball-only score; the 2024 task ignores the ball | No public benchmark measures this problem. The development benchmark of section 6 is needed | search |

The review found no published work on following one game ball among spare balls from a fixed
panoramic camera. The parts are standard and the combination is this project's own.

**Physical facts**

| Fact | Source | Value | Read |
|---|---|---|---|
| Hardest instep kick, trained youth | Rađa et al., PLoS ONE 14(5):e0217101, 2019 (radar, best of three) | U-15 90.6 to 100.3 km/h; U-17 100.9 to 107.4; U-19 106.9 to 111.3 (group means; SD 4 to 9) | yes |
| Kick speed, all levels | Kellis and Katis, J. Sports Sci. Med. 6:154-165, 2007 | 18 to 35 m/s; 32 to 35 m/s at the 1990 World Cup | yes |
| Kick speed at a target, by age | Vieira et al., Res. Q. Exerc. Sport 89(2), 2018 | Means from 48.5 km/h (U9) to 76.9 (U15) and 98.7 (U20) | search |
| Ball | IFAB Law 2 | 68 to 70 cm round, 410 to 450 g | search |
| Air drag | Kiratidis and Leinweber, arXiv:1710.02784 | Drag coefficient about 0.14 to 0.21 above a critical speed of 13 to 19 m/s, about 0.5 below it | search |
| Rolling on turf | FIFA quality programme ball-roll test | The ball leaves a ramp at about 3.2 m/s and should roll 4 to 10 m. Derived: about 0.5 to 1.3 m/s² | search |
| Bounce | FIFA quality programme rebound test | 0.60 to 1.00 m from a 2 m drop. Derived speed ratio 0.55 to 0.71 | search |

**Virtual camera**

| Source | What it does | Result it reports | What this design takes | Read |
|---|---|---|---|---|
| Grundmann, Kwatra, Essa, CVPR 2011 | A linear programme minimises the weighted L1 norm of the path's first, second and third differences, so the path is made "only" of "segments resembling a static camera, (uniform) linear motion, and constant acceleration". The crop's corners are constrained to stay inside the frame | No user study; the third-difference weight is the largest | The planner's objective and its two hard constraints: section 4.8 | yes |
| Kim, Koh, Boyd, Gorinevsky, SIAM Review 2009 | L1 trend filtering: piecewise-linear trends at a cost near linear in the number of samples | (method paper) | A whole half is a cheap solve | search |
| Carr, Mistry, Matthews, ACM MM 2013 | Sports virtual camera: L1 trend filtering with a window into the future, then a hysteresis trigger that looks up to 4 s ahead | A causal moving average is about twice as far from the human operator's path | Look-ahead plus hysteresis is what makes motion look intended | search |
| Chen, Le, Carr, Yue, Little, CVPR 2016 | Learns an operator's pan from player positions with a smoothness term in the loss | Preference study, soccer: no automatic method does well, which the authors put down to the missing ball; the human path is nearly piecewise linear | A soccer camera needs the ball. Players alone are a fallback. A piecewise-linear target supports the L1 form | search |
| Gandhi, Ronfard, Gleicher, CVMP 2014; Rachavarapu et al., Computer Graphics Forum 2018 | Offline crop paths as a convex programme: L1 on derivatives, subject inside the crop, crop inside the source, room in the direction of motion, a hard cap on pan speed | About 10 minutes to solve 90 minutes of video (2018) | The constraint set of section 4.8, and evidence that a full game is affordable | search |
| Ariki, Kubota, Kumano, IEEE ISM 2006 | Soccer crop with a dead zone: the view holds while the ball is inside an inner frame, which is shifted to leave space ahead of the ball; minimum shot durations | Subjectively still below broadcast | The safe area and lead room of section 4.8. The L1 solve yields the holds without a separate rule | search |
| Zsíros, master's thesis, Brno 2023 (not peer reviewed) | A static wide camera: ball and player centroid fused in a particle filter; the view zooms out as ball uncertainty grows | Ball in frame in 7 of 10 highlight clips | The closest published setup. Widening on uncertainty: section 4.8 | search |
| Chen and De Vleeschouwer, CVIU 2010 | Chooses views by completeness against closeness, smoothed per possession | States that the field lacks an objective measure for produced video | Tightness (S7) as the counterweight to in-frame share | search |

- **Pan speed.** The cinematography rules of thumb the review found (a picture width in 5 to
  7 s) are for scenic pans. A ball crossing the field at 20 m/s seen from 40 m moves at about
  29°/s, so a camera that follows it must exceed those rules. The limits in section 4.9 are
  set from ball motion and the current planner's baseline, and question 3 of section 9 asks
  Mark to confirm them.
- **Lost ball and stoppages.** The review found no paper that measures camera behaviour when
  the target is lost or play has stopped. Section 4.8's table is this project's own, built on
  DECISIONS 2026-07-23 (h).
- **Judging the result.** Every system the review read was finally judged by people watching,
  and every automatic one lost to a human operator. Mark's side-by-side check stays the last
  step.

### 4.2 Geometry: one camera model

- **Model.** Source pixel → view ray by the panorama projection the renderer already uses.
  Camera pose and height from the outline's 10 points and the field size. Ground position by
  intersecting the ray with the field plane.
- **Why.** A flat homography on the panorama bends the interior and is meaningless above the
  horizon. Ray geometry gives the true image of a straight line, a correct metres-per-pixel at
  every point, and a position for a ball in the air (section 4.4).
- **In-field test.** In ground metres: inside the field rectangle, with a signed distance to
  the nearest line. It is a feature and a state input, never a filter (R4).
- **For a customer.** Nothing new to enter.
  - The outline comes from the field-outline model in `field_detect`. It needs 6 of the 10
    points found with confidence and stops the chain otherwise
    (`steps/field_detect.py:78`, `:161`). It found 3 of 10 on one game in EXP-FIELD-1.
  - The manual route today is the 10-point editor in the annotation server
    (`training/annotation_server.py:1953`). A customer-facing version is outside this design.
  - Because the outline is evidence and never a filter, an outline that is a little off costs
    accuracy, not the ball.
  - Field size: assumed (95 × 60 m), with no entry asked of the customer. An error in it
    scales all metres together. The speed cap has about 25% of headroom over youth kick
    speeds for that. Gravity does not scale, so the flight fit estimates the scale as a
    by-product, and replaces the assumption only if novel idea N3 passes its test.
- **Check before use.** Geometry through the curved projection has already cost this project
  one bug class (DECISIONS' current state). The replacement is certified on non-gate games
  before any stage depends on it: field lines drawn through the model must lie on the painted
  lines.

### 4.3 Candidates

- **Keep recall.** The detector is not rebuilt here. Candidates keep score, size and time.
- **Tag, do not filter.** Each candidate carries its ground position, its signed distance to
  the field lines and its region: in field, in the out-of-play apron (a few metres beyond the
  lines, where throw-ins and corners are taken and balls are fetched), or beyond.
- **A quota per region.** B's top 20 are taken per region, so candidates beyond the apron
  cannot push an in-field ball off the list. The reason is arithmetic: B's band is a
  rectangle that reaches beside and behind the field, and 20 places are shared by all of it.
  Whether the quota helps is not assumed. It is one of E5's named recipes, tested on the
  benchmark.
- **Scores on the selector's scale.** A selector is trained on its own detector's candidates
  (EXP-BALL-79).

### 4.4 Motion model

One filter per motion phase, with the phase as a discrete state. The published ball trackers
model the phases the same way: rolling, flying, in possession, out of play (section 4.1). The
general tracking literature's filter for dynamics that switch is the interacting multiple
model (IMM: one Kalman filter per mode, mixed by mode probabilities). The search for this
design found no sports-ball paper that uses IMM by name, so the phase model is the standard
part and IMM is one ordinary way to run it.

| Mode | Dynamics | Observed as |
|---|---|---|
| Ground | Constant velocity on the field plane with rolling deceleration | Ground position |
| Air | Ballistic: a straight ground track slowing under air drag, height under g = 9.81 m/s² | A view ray. The image point leaves the ground outline while the ball is up |
| Above the view | The air state carried on while the ball is over the top of the panorama | Nothing, and nothing is expected: coasting here is correct, not a miss (from the second design) |
| Held or hidden | Moves with the carrier or stays put, at player speed at most | Often nothing |

- **(a) Speed limit in metres.** The limit is a ground speed, converted to pixels by the
  camera model, so a far ball may move few pixels per frame and a near ball many.
  - Today: priced against 48.7 m/s, forbidden only near 146 m/s.
  - Published: the hardest instep kicks of trained U-15 players average 91 to 100 km/h
    (25 to 28 m/s), U-19 107 to 111 km/h (30 to 31 m/s), and World Cup shots reached 32 to
    35 m/s (section 4.1).
  - Proposed: a hard cap of 36 m/s on ball speed (1.85 m per source frame), about 4 standard
    deviations above the fastest youth group mean. The prior below the cap is set from speeds
    measured along human-labelled sequences on non-gate games. Measurement noise is added in
    pixels through the camera model, as today.
  - The cap is the same for every team. An age setting would only tighten it.
- **(b) Flight.** A ball in the air projects above its ground point, and above the horizon
  once it is higher than the camera. That is why an aerial ball's image point leaves the
  outline. The model fits launch velocity to the rays seen in flight and predicts the landing
  point and time. With no detections in flight (a long punt that leaves the top of the
  image) it still gives a landing corridor from the launch, which is what the camera needs.
  - Drag matters. For a ball of regulation size and mass it slows a 20 m/s ball by about
    4 m/s² and a 30 m/s ball by about 9 m/s² (computed from the published drag coefficient).
    A plain parabola overshoots a hard kick's landing by metres within 2 s. The model carries
    one drag term, and its landing region grows with flight time.
- **(c) Ground.** Rolling deceleration (about 0.5 to 1.5 m/s² on turf, derived from the
  standard ball-roll test) and bounces as a decaying sequence of short flights (rebound speed
  ratio about 0.55 to 0.7 from the standard rebound test). Both narrow the prediction during
  occlusion. Neither is a hard rule.
- **Gating.** A candidate joins a track only inside the predicted region (statistical gate)
  and inside the hard reach for the mode (I1).
- **What is standard.** Phase-specific physics (a line for a rolling ball, a curve for a
  flying one, no physics while a player has it) is established: section 4.1's rows on Ren,
  Maksai and Metzler. Published 3D fits mostly use several cameras. From one camera the
  height of a single observation is ambiguous, and it is the fit over a whole flight that
  resolves it, which is why E4a measures landing error before anything depends on it. The
  shipped code already has a launch cone and an out-of-bounds cone as bonuses on a
  position-only path. This replaces the bonuses with the model they approximate.
- **Smallest test.** E4 in section 7.

### 4.5 Association: track every ball-like object, then choose the game ball

**Step 1. Short tracks (causal).** Every candidate stream that moves consistently becomes a
short track with its own filter: the game ball, a spare ball by the bench, a ball on the next
pitch, a player's head that fires for a second. A track starts on unexplained candidates and
ends after a run of misses. This is ordinary gated multi-object tracking.

**Step 2. Evidence per track.** Each track gets a log-likelihood ratio, game ball against
anything else, from terms that only exist along a track:

| Evidence | Meaning | Constraint |
|---|---|---|
| Selector score along the track | The learned per-frame evidence, summed | 11 |
| Origin | Does it begin where the game ball's track ended (an exit, a flight, a restart), or from nowhere? | R5 |
| Alibi | Was this object already there, standing still, while the game ball was confidently tracked elsewhere? | R5, 9 |
| Motion | Speeds and accelerations within the model; a dwell outside a restart is unlikely in active play | R2 |
| Region | In field, in the apron after an exit, or beyond | R4 |
| Players | Do players converge on it? (section 4.6) | 4 |
| Size | Consistent with the camera model, as a soft term only (hard size rules failed: EXP-BALL-17, EXP-BALL-56) | |

The alibi term is what a path over points cannot express. A spare ball has a history. Once it
has been seen lying still while the game ball was elsewhere, it stays "not the ball" until it
moves. If a spare is thrown in as a replacement it starts a new moving track at a restart
spot, which the play-state model expects.

**Step 3. One path per half (global).** A shortest-path search over tracks and gaps picks the
sequence of tracks that is the game ball. It is the single-object case of standard
network-flow tracking. Links between consecutive tracks are priced by the motion model for the
gap:

| Gap | Legal when |
|---|---|
| Hidden on the ground | The next track starts within rolling or carrying reach |
| Flight | It starts inside the ballistic landing region |
| Out of play | It starts in the restart region for that exit (below) |
| Lost | None of the above: the cost rises with time, and a far track must be long and well supported before it can take over (R3) |

**The play-state model (rules of soccer).** A small state machine runs along the path:

| State | Entered when | Where the ball may be | Leaves to |
|---|---|---|---|
| In play | Kickoff or a restart | Field, and the air above it | Out, stopped |
| Out over a touchline | The track crosses or dies at a touchline heading out | The apron near the crossing, while it is fetched | Throw-in at the crossing |
| Out over a goal line | The same at a goal line | The apron behind that line | Goal kick from that goal area, or a corner at the nearer corner |
| Goal | The track ends in a goal mouth | The goal, then the centre | Kickoff at the centre spot |
| Stopped in field | The ball stands still with players around it | Where it stopped | Free kick there |
| Not in play | Outside the halves (`phase_detect` or human halves) | Not tracked | Kickoff |

- The ball that goes out is followed as far as it travels. Continuity decides that, not the
  apron: Mark labels the out-of-bounds ball "ball", and those frames are scored.
- While out, a *new* track may take over only in the exit apron or at a restart spot. The rest
  of the frame is not eligible. Today the restart spots earn a bonus and everything else stays
  eligible.
- The ball that comes back may be a different ball. The model expects *a ball at the restart
  spot*, not the same object, which is how youth games with spare balls run.
- Kickoffs at the start of each half use the anchor that `rerank` already accepts.
- **Where the restart regions come from: the Laws of the Game, not earlier measurements.**
  The only re-entry distances this project has measured came from held-out games, so they
  are not used. The centre of each region is fixed by the Laws (IFAB, Laws 8, 15, 16 and 17):
  a throw-in from the point where the ball crossed the touchline; a goal kick from anywhere
  in the goal area (18.3 m wide, 5.5 m deep on a full-size field, scaled to the outline); a
  corner kick from the corner area (1 m radius) nearest the crossing; a kickoff at the
  centre mark.
  - The crossing point is the track's own extrapolation to the line, with its uncertainty.
  - How far from those places restarts really happen in youth games (a throw-in is rarely
    taken exactly at the crossing), and how long they take, are widths and timings. They
    start wide, at 10 m around each place and no time limit, which is a declared starting
    value and not a measurement. They are then fitted on human labels of non-gate games
    only, before E3 runs, and recorded in EXPERIMENTS.
- Stopped play is where the camera wandered most: 56% of the divergent frames in the Pittsford
  viewport labels were stoppages (DECISIONS 2026-07-23 (h)).

**Step 4. Smooth.** A smoother per mode over the chosen path gives position, velocity,
uncertainty and state at every source frame.

**Why not keep the point-level search and add terms?** Origin, alibi and dwell need an
object's history. The current search carries one frozen exit point through the miss state as a
stated approximation (`ball_tracker.py:606-609`). EXP-BALL-32 put it plainly: physics removed
98.6% of the teleports and identity did not change. The first arm (E1) can still be built as
the smallest step: tracks are formed, and their evidence is fed to the existing search as
per-candidate priors. The full path over tracks follows only if E1 clears its bar.

### 4.6 Players

- **Input.** Person boxes from the person model that `phase_detect` already ships, run at
  about 2 Hz on the frame at reduced scale (today it runs once every 12 s). Foot points become ground positions through the camera
  model. Boxes are inputs only, never training targets (constraint 11).
- **Cost.** At most 0.25 h per game on the integrated-GPU laptop, the cap EXP-BALL-80 set.
- **Three uses.**
  1. Track evidence: players converge on the game ball and ignore a spare. Soft, because a
     clearance leaves the cluster. The existing action-density prior records +5 points of
     viewport recall at weight 0.5 and a loss above it (`ball_tracker.py:316-318`).
  2. Restart evidence: a player standing at the touchline crossing is a throw-in about to
     happen.
  3. Fallback target: when the ball is lost in play, the camera frames the play, not a guess.
- **Test.** E7 in section 7, on the deciding games. EXP-BALL-80's arm (c) stands as declared
  in its own record; its screen reads the two fit games, one of which is reported only here,
  so it does not switch E7 on or off.

### 4.7 The track handed to the planner

`trajectory/2`, one row per source frame: position, a 2 × 2 uncertainty, the play state, and a
second hypothesis when the search finds two paths of similar cost. `null` is kept for "not in
play". Today's `[x, y]` rows hide every distinction the planner needs.

### 4.8 Camera planner

**Formulation.** Solve the whole half as one optimisation (standard for offline virtual
cameras; section 4.1). Variables per frame: pan, tilt and view width. Minimise the weighted
absolute first, second and third differences of each. That yields a path made of holds, steady
pans and eased transitions, which is what an operator on a tripod produces. Subject to:

1. **Inclusion.** The ball's uncertainty region lies inside a safe area of the frame, shifted
   to leave room ahead of the ball in its direction of travel.
2. **Limits.** Pan, tilt and zoom speed and acceleration stay under the limits in section 4.9
   (I2).
3. **Panorama.** At most 5% of the output frame may lie outside the source, on any frame
   (R8), computed with the renderer's own projection. Mark chose "Allow a little black" over
   none (relayed 2026-12-06). Today the top cap alone allows 8° of sky, and the steward
   measured a median of 16 to 17% black on one game. The 5% limit tightens the 2026-07-10
   choice (STATUS: the extreme corner "shows the honest black source edge"). Recorded in
   DECISIONS 2026-12-06.
4. **Width.** Between the tightest and widest calibrated views (46° to 58° today).
5. **One view.** The planner also solves the vertical framing that the renderer solves today
   (`render.py::_solve_framing`), so the planned view is the rendered view and both metrics
   are scored on the same path (from the second design).

Inclusion is a penalised constraint, so an impossible moment degrades to "as close as the
limits allow" and the solve never fails.

**Uncertainty decides the width, the state decides the target (R7).**

| Situation | Target | Width |
|---|---|---|
| Ball tracked | The ball, with lead room | Calibrated zoom curve |
| Uncertainty growing (hidden, a few seconds) | The predicted region | Widens to hold the region |
| Flight | The corridor from launch to predicted landing; the pan starts with the kick | Wider, eased |
| Two hypotheses | Both, if they fit the widest view; otherwise the better supported, held | Widest |
| Out of play | The exit point, settling on the restart spot | Dead-ball view, steady |
| Stopped in field | Where it stopped | Dead-ball view |
| Lost in play | Last known area, drifting slowly to the player cluster | Widest |

The camera never cuts to a new place. A legitimate switch (the ball really is elsewhere) is
executed as a limited-rate pan while wide.

**Cost.** A sparse linear programme, solved at the detected-frame rate and interpolated
smoothly to every frame; `scipy` is already a dependency. Its run time on the laptop is
measured in E2 against R9.

### 4.9 Co-metrics and their limits

In-frame share stays the release metric. A design must not buy it by twitching, by staying
wide, or by showing black. Every co-metric is computed from the per-frame view the renderer
would execute (`_frame_view`), in angles, over active play.

| # | Co-metric | Definition | Limit |
|---|---|---|---|
| S1 | Pan speed | Absolute pan rate in °/s: p95, p99, max | max ≤ 45°/s (about one view width per second); p99 ≤ baseline |
| S2 | Pan acceleration | Absolute second difference in °/s²: p99, max | p99 ≤ 40°/s²; max ≤ 120°/s² |
| S3 | Whip-pans | Runs above 30°/s, per 10 min | ≤ baseline |
| S4 | Hunting | Quick reversals per 10 min: the pan moves 2° or more one way, then 2° or more back, twice within 2 s | ≤ half of baseline |
| S5 | Zoom | Rate in %/s (p99) and zoom reversals within 2 s | p99 ≤ 8 %/s; reversals ≤ baseline |
| S6 | Jitter | p99 of frame-to-frame pan acceleration in output pixels | ≤ baseline |
| S7 | Tightness | Median view width, and share of frames wider than 52° | median ≤ baseline + 2°; wide share ≤ baseline + 10 points |
| S8 | Black | Share of the output frame outside the source, per frame | ≤ 5% on every frame; the share of frames with any black is reported |
| S9 | Tilt | Absolute tilt rate in °/s (p99, max), tilt acceleration (p99), and tilt reversals per 10 min: 1° or more one way, then 1° or more back, twice within 2 s | max ≤ 15°/s; rate p99, acceleration p99 and reversals ≤ baseline |

Mark's answer to S1 to S8 (relayed 2026-12-06): "Use the proposed numbers". For S8 he chose
"Allow a little black"; 5% is the proposed size of "a little". **S9 is new in draft 3 and
Mark has not seen it.** It is binding from now and is a proposal until he does. Without it a
camera could bob up and down with a steady pan and zoom, keep the ball in, and pass S1 to S8;
and this design moves vertical framing into the planner, which makes that possible. Its one
absolute number, 15°/s, is the top of what today's planner commands on the fit games (below).

**How the guards are applied.**

- **Per game.** Every limit holds on each deciding game separately, over all its active-play
  frames. "Baseline" is that game's own frozen value. Nothing is averaged across games.
- **Frozen first.** The baseline is today's chain on the clean detector and selector,
  rendered view by view. Its S1 to S9 values for every deciding game are written to
  EXPERIMENTS before any challenger is run. A deciding run that finds no frozen baseline,
  a missing S value or a violated limit stops with a non-zero exit. It does not warn and go
  on.
- **Which limits bind, and when.**
  - Today's planner itself breaks the absolute limits (below: pan up to 71°/s, acceleration
    up to 247°/s²). So while it is in the chain, an arm that changes only the trajectory is
    held to its comparator: on each deciding game, no baseline-relative measure of S1 to S9
    is above the comparator's value, S7 keeps its stated allowances, and the share of frames
    over 5% black is not higher.
  - From E2 on, and for the finalist, the whole table binds, absolute limits included.

**Baseline, first reading.** From the planner's commands on the two fit games (four halves,
129 min; the current model + v7 at one frame in eight; computed here):

| | Value |
|---|---|
| Pan speed p95 / p99 / max | 18 to 20 / 27 to 35 / 43 to 71 °/s |
| Pan acceleration p99 / max | 44 to 48 / 171 to 247 °/s² |
| Whip-pans above 30°/s | 2.9 to 7.2 per 10 min |
| Quick reversals | 11 to 15 per 10 min |
| Zoom rate p99 | 7.2 to 7.6 %/s |
| Frame-to-frame acceleration p99 | 4.4 to 4.9 output px |
| View past the panorama's sides | 3 to 6% of frames |
| Tilt speed p95 / p99 / max | 3.9 to 4.5 / 6.7 to 7.7 / 10 to 15 °/s |
| Tilt acceleration p99 | 8 to 10 °/s² |
| Tilt reversals of 1° | none |

These came from commands, not rendered views (the renderer also adjusts vertical framing),
from a chain that cannot ship, and one of the two games is reported only. They show the
scale. **The rule is fixed now; the numbers that bind are the frozen ones described above.**
The absolute limits (S1, S2, S5, S8, S9's maximum) hold whatever the baseline says.

Reported beside them, with no limit: the jitter measure of the second design (RMS of pan
about its 1 s moving average), and how the path fares against the second design's stricter
limits (max pan 30°/s, p95 12°/s, tilt 10°/s, 2 reversals a minute). If Mark's side-by-side
review rejects a passing path, the limits change by a dated decision, never by fitting.

### 4.10 Mark's suggestions

| Suggestion | Verdict | Where it lives, and why |
|---|---|---|
| The in-frame objective | **Adopted** | The single decision metric, with section 4.9 as guards |
| Previous location as an input | **Adopted, as the motion model** | Section 4.4 and 4.5. As a selector feature it failed its gate on the current chain (2 recoverable misses, EXP-BALL-80) and carries exposure bias. As the tracker's prediction it has neither problem |
| Physical continuity | **Adopted** | Sections 4.4, 4.5 and invariant I1 |
| Player clusters | **Adopted, soft, behind its declared test** | Section 4.6. Also the camera's fallback target |
| In-field only | **Adopted as evidence, rejected as a filter** | Sections 4.3 and 4.5. The game ball is outside the outline on a third or more of labelled frames (section 3.2; constraint 8). Balls beyond the apron with no path from play are excluded by origin, not by position |
| Rules of soccer for out of bounds | **Adopted** | The play-state model in section 4.5, and the camera's restart behaviour in section 4.8 |
| The selector returns the frame, not the ball | **Adopted in the planner; tried directly as N1** | The planner frames a region. EXP-BALL-80's soft-target arm (b1) stays as declared |
| Tracked tiles | **Fits, after association is fixed** | It is the same prediction used to schedule detection. Tiles around a wrong lock would hide the real ball, so the track has to be trusted first. Sweeps are triggered by track uncertainty and always include the restart regions. The recipe is chosen in E9 on the development games |
| Backfilling after a miss | **Fits, generalised** | Extra detection (skipped frames, extra tiles) where the track is uncertain: along the landing corridor, at the exit apron. Tested as E5 |
| Near/far band routing | **Parked by its own bound** | EXP-BALL-75's run-time measurement: under 0.1 s per frame saved on the tracked path. Unrelated to selection misses |
| Matching the reference tool's speed | **A constraint, not an objective here** | R9. Tracked tiles are the route to it, and they need a track that can be trusted first |
| More labels, or the viewport tool | **Adopted narrowly** | One ask: the time-uniform truth set of section 6. The viewport tool is used only if Mark wants to set the smoothness limits by example |
| "Don't reward static" | **Extended** | From a per-cell occupancy to a per-object history (alibi, dwell) |
| "Hold the camera where the ball was when play stopped" | **Adopted** | The out-of-play and stopped rows of section 4.8 |
| Kickoff anchor ("one clear anchor per game") | **Adopted** | Wire the existing `anchors` input from the phases |

### 4.11 Dead ends this design does not repeat

History, as the project's records require it to be read. Several of these results were
measured on held-out games. They explain why an approach is not built again. They set no
number in this design, and any mechanism the design does share with them is tested again on
the development benchmark before it is adopted.

| Tried | Result | Entry |
|---|---|---|
| Hard in-field gate on selection | No change on the heatmap chain; would now drop the real ball | EXP-BALL-17; constraint 8 |
| Blanket detection margin beyond the lines | In view .915 → .600 | EXP-BALL-38 |
| Edge-directional off-field gate on points | Did not help: a crowd 7 px behind the far line is reachable as a "crossing" | EXP-BALL-38. Object history is what separates them |
| Hard size gate; size continuity | Lower ceiling; collapse | EXP-BALL-17, EXP-BALL-56 |
| A tight metres gate without depth noise | Excluded the true far ball | EXP-BALL-11, EXP-BALL-17 |
| Looser gates to "find" the ball | Teleports (1,328 on one game) | EXP-BALL-32 |
| Interpolating a flight to a guessed landing | Negative: no trustworthy landing | EXP-BALL-40. The ballistic fit predicts the landing from the launch |
| Field position as a selector feature | Traded near for far | EXP-BALL-64, EXP-BALL-65 |
| Track history as selector features | Exposure bias; 2 recoverable misses | EXP-BALL-80 |
| A selector on another detector's score scale | .135 in frame | EXP-BALL-79 |
| Windowed scan-and-track detection on the heatmap model | About 8 points of R15 for a 2× speed-up | EXP-DEV-1 |

---

## 5. Novel ideas (separate from the standard design)

Each is optional and has its own small pilot. A pilot can show that an idea is worth a real
test. It cannot adopt anything: an idea enters the main line only as a named arm under
section 6's rule. Each pilot states the least it needs; below that it is "not decided". None
asks Mark for a label.

**N1. Choose the view directly.** Skip "pick the ball, then frame it". Run the path search
over camera positions: about 128 pan bins per detected frame, each scored by the probability
that the ball is inside a view centred there (the sum of candidate and track probabilities in
that window), with the same smoothness limits as transition costs. It optimises the stated
objective directly and does not care which of two nearby candidates is the ball. This is
Mark's "return the frame that it thinks contains the ball", done by search.
- *Experiment:* CPU replay on the working set from saved selector probabilities, against
  select-then-plan on the same detections. It is a rendered arm, so it is judged by
  section 6's rule like any other, with S1 to S9.

**N2. Whistles as play-state evidence.** `phase_detect` already finds whistles in the audio.
A whistle marks a foul, a goal or a kickoff: the stoppages a ball crossing a line does not
announce.
- *Pilot:* on deciding games, the share of stoppages with a whistle within 2 s, and the
  false-alarm rate in open play. Stoppages and open play are taken from working-set frames a
  person has labelled out of play or in play. Worth an arm only above 50% and under one
  false alarm per minute. Needs 30 stoppage frames and 20 minutes of labelled open play. It
  describes the whistle detector; it says nothing about camera benefit.

**N3. Gravity as the ruler.** The field size is assumed, so all metres carry one unknown
scale. Every clean flight is a measurement of g in those metres. The scale that makes
g = 9.81 calibrates the game with no user input.
- *Pilot:* fit the scale on the flights of each deciding game and compare it with that
  field's size measured from a map. Promising only if they agree within 5% on every deciding
  game that has 10 or more usable flights. One field cannot show it; fewer than two such
  games is not decided.

**N4. A track-health signal.** One number per second for "the track may be wrong", from track
evidence alone (weak origin, no players nearby, a competing hypothesis). It drives the widen
and hold behaviour, and in the product it could flag a game for a second look.
- *Pilot:* computed from the base chain alone, then compared with the base chain's own
  result on labelled working-set frames: how well it separates in-frame from out-of-frame
  frames (area under the curve). Promising above 0.8. Needs 40 out-of-frame frames. The
  widening it would drive is a separate arm (E6).

**N5. Time out of view gives the height** (from the second design). When a ball leaves the top
of the panorama, the time until it comes back fixes its apex under gravity. With the exit ray
that pins the arc after the fact, which is enough offline.
- *Pilot:* on E4a's flights that leave the top of the image, landing error with and without
  the apex term, paired. Promising if the median error falls by a quarter. Needs 10 such
  flights.

**N6. The ball's shadow** (Mark's observation in EXP-BALL-40; from the second design). On
sunny games the shadow's ground point and the ball's ray give the height directly.
- *Deferred.* A fair test needs a person to mark the shadow, since a search that returns a
  dark patch near its own prediction would pass by construction. Those marks are not asked
  for. It is recorded as an idea and not tested here.

---

## 6. The development benchmark

Every design experiment runs here first. Only finalists reach the gate.

- **Games (fixed 2026-12-06, before any score exists).**

  | Game | Role | Why |
  |---|---|---|
  | `heat__2026.05.30_vs_Fairport_away` | Decides | Fit game of EXP-BALL-79; its 200 labels are EXP-BALL-80's |
  | `heat__2026.06.08_vs_Hilton_Heat_Flaitz_away` | Decides | Most recent qualifying game |
  | `heat__2026.06.06_vs_Lakefront_SC_Sullivan_away` | Decides | Second most recent qualifying game |
  | `heat__2026.05.28_vs_Fairport_away` | Decides | Third most recent qualifying game |
  | `heat__2026.06.07_vs_BU15_-_Flaitz_away` | Reported only | Fit game of EXP-BALL-79, at a gate game's venue (below) |

  - **Decides** means the game's frames enter the pooled difference that adopts or rejects an
    arm, and every threshold in section 7. **Reported only** means its row is printed beside
    the others and enters no decision.
  - Rule for the added games: the most recent games in `game_registry.json` that are not gate
    or held-out games, are Reolink 7680 × 2160, are complete, have halves set by a person in
    `game.json`, and are at a venue no other benchmark, gate or held-out game uses. All three
    were checked against the registry and their `game.json` on 2026-12-06 (human halves,
    human-set outline).
  - **Venue check (2026-12-06).** The data does not name venues, and the "home" and "away"
    in a game's name turned out not to tell them apart. One frame was decoded from each game
    below and compared by surface, markings, goals and background. No truth label was read.

    | Venue, by appearance | Games seen there |
    |---|---|
    | Grass park: tree line along the far side, white houses beyond the right end, car park at the far left | BU15 06.07 (fit), Lakefront SC home 06.07, Lakefront SC away 06.10, Pittsford 06.01, **Chili Vortex 07.06 (gate)**, **Irondequoit 06.15 (held out)** |
    | School stadium: artificial turf, American-football markings, running track, grandstand | Hilton Heat Flaitz 06.08 |
    | Open complex of many pitches with a clubhouse and a fenced car park | Lakefront SC Sullivan 06.06 (15:27), Fairport 06.06 (08:20) |
    | Grass field ringed by trees, houses at the left end, cars along the far side | Fairport 05.30 (fit, 16:17) |
    | Park with mature trees and houses along the far side | Western NY Flash 05.30 (12:35) |
    | Park with a green-roofed open pavilion, a playground and a farm silo beyond the right end | Fairport 05.28 |
    | Grass complex of many pitches, trees close on the left | Spencerport 05.31 (gate, 10:08) |
    | Grass complex of many pitches, trees close on the right, low buildings far left | West Seneca 05.31 (15:06) |
    | Park with large mature trees | Niagara Falls 07.12 (gate) |

  - What the check changed, in date order. Lakefront SC away 06.10 was the first pick by date
    and fails the venue rule, as do Lakefront SC home 06.07 and Pittsford 06.01. Of the two
    06.06 games at one complex, Lakefront SC Sullivan is taken: it is the later one, and its
    outline was set by a person (Fairport 06.06 has a detected outline). West Seneca 05.31 was
    recorded five hours after the Spencerport gate game on the same day at a complex that
    looks alike, so it is treated as the gate's venue. Western NY Flash 05.30 was recorded
    four hours before Fairport 05.30 on the same day, and one frame cannot rule out one park,
    so it is not taken either. Fairport 05.28 is the next game that passes.
  - The first question asked was whether 06.08 and BU15 06.07 share a field. They do not:
    one is a turf stadium, the other a grass park.
  - **BU15 06.07 is reported only.** It looks to be at the same park as the Chili Vortex gate
    game and the held-out Irondequoit game (the second design's own check agrees). No truth is
    shared, so the gate rule as written holds. But an arm chosen partly on BU15 would be
    chosen partly on that gate game's venue, and the gate would then say less about a field
    the chain has not seen. Its labels are still collected, for EXP-BALL-80, and its row is
    printed. The gate itself stays as written (section 8).
  - Limits of the check: one frame per game, judged by eye. It separates venues that look
    different. It cannot tell two pitches of one park apart, so a doubtful case is treated as
    the same venue.
  - 06.08 is the hard one (artificial turf, extra markings). Per-game rows are always
    reported.
  - Never used: the three gate games, Irondequoit 06.15, and their same-opponent siblings
    `heat__2026.06.04_vs_Irondequoit_away` and `heat__2026.05.27_vs_Chili_Vortex_away` (the
    second design's guard, adopted).
- **The chain that decisions run on.** Every deciding comparison uses a chain that is clean
  end to end: the detector and selector of the arm the release gate allows to pass (B_selB,
  or A_selA if the gate settles on A; DECISIONS 2026-12-05 (b)), at the product's settings.
  Selector v7 was trained on labels from a reference model (EXP-BALL-73), so no result on a
  v7 chain adopts anything: it is a historical screen. Before a deciding run, EXPERIMENTS
  records the detector checkpoint's digest, the selector's digest and the fold that leaves
  the scored game out, the frame step, and the projection. The scorer refuses a run whose
  inputs do not match the record.
- **Truth frames: lists bound by a manifest.** Each deciding game has a list of 200 frames,
  uniformly random over active play, fixed seed. Being on a list does not mean being
  labelled.
  - Hilton 06.08, Lakefront SC Sullivan 06.06 and Fairport 05.28: the gate's own draw,
    `render_gate truth-set --n 200 --seed 0`, over the human halves with no kickoff guard.
  - Fairport 05.30: EXP-BALL-80 step 2's draw, which is the same command over that game's
    active play with a 15 s kickoff guard. The two draws are not the same frames, so this
    design takes EXP-BALL-80's for this game: a label then serves both.
  - A committed manifest per game holds the game id, the video segment names, the global
    frame ids, the ranges and guard they were drawn over, the seed, and the batch of each
    frame. The scorer hard-fails when a label, a candidate file or a camera path does not
    match the manifest's game, frame ids and frame step.
  - A seeded shuffle (seed 0) cuts each list into four batches of 50. Each batch is a
    uniform random sample on its own.
  - Labels are made in the far-ball labeller with no hint, as ball, not visible or out of
    play. Frames are shown shuffled, with nothing that tells which arm or rule asked.
- **Two sets, never mixed.**
  - **Working set:** batches 1 and 2 of each deciding game. 400 frames, about 350 scored.
    Every arm comparison is made here.
  - **Confirmation set:** batches 3 and 4. 400 frames, about 350 scored. No frame of it is
    labelled, and no arm is scored on it, until one finalist chain is frozen and recorded.
    It is read once.
  - Why the split: the same working frames choose every step, so the chain that comes out is
    partly chosen by luck on those frames, and its level there is flattering. The
    confirmation set has chosen nothing.
- **Labelling rule: a frame is labelled only when its label can change a decision.** Mark
  (relayed 2026-12-06): "Just make sure you are asking me for labels that are valuable to
  you - my time is valuable!" Every ask states its frame count and minutes first. Rate:
  about 14 frames a minute (EXP-BALL-80: 400 in 25 to 30 min).

  | Decision | Labels it uses | New frames | Mark-minutes |
  |---|---|---|---|
  | Which stage loses the frames, and so the order of work (E0) | Hard-frame labels already made on the deciding games | 0 | 0 |
  | S1 to S9 for any arm, E0b's mechanism reading, run time | None: computed from camera paths | 0 | 0 |
  | Adopt, drop or call inconclusive one arm against the base | Working-set frames where the two arms' views are not identical and no label exists yet | The count is computed first; 400 at most over all comparisons together | 29 at most, in total |
  | Is the frozen finalist ready for a gate attempt | Confirmation set: batch 3, then batch 4 only if undecided | 200, then 200 | 14, then 14 |
  | Is detection or the planner the limit (E0c) | Run only if E0 points away from association. 12 segments of 10 s on one deciding game, one frame in eight | 300, outside the lists, and only with Mark's agreement first | 21 |
  | E4a's flight fit | Consecutive labels already made; new ones only below 20 flights | At most 180, outside the lists, and only with Mark's agreement first | At most 13 |

  - **The ceiling.** This design's worst case is the 800 list frames on the four deciding
    games: 57 minutes, of which the last 14 to 29 are spent only when a finalist exists. BU15's
    200 are not asked for by this design (EXP-BALL-80 may ask for them). The 1,000 Mark agreed
    to stays the ceiling. E0c's segments and E4a's flights are consecutive frames, a
    different kind of label from the list frames Mark agreed to. Neither is covered by that
    agreement, and each is put to him through the Orchestrator, with its minutes, before any
    is asked for.
  - **What the existing labels can and cannot do.** They were collected on hard frames. They
    can attribute misses to stages and set the order of work. They cannot give a share of
    time, a level or an adoption (DECISIONS 2026-12-04). Gate labels are used by the gate
    only.
- **Score.** End to end through the product chain and the renderer's own per-frame view, by
  the gate scorer's code and its own rule for which human verdicts count: in-frame share per
  game and pooled, plus S1 to S9.
- **Comparing two arms on the working set.**
  1. Both arms run on every deciding game before any label is asked for. S1 to S9 need no
     label, so they are computed first: an arm that fails a guard is dropped without
     costing Mark a click.
  2. **A frame is skipped only when no label could separate the arms.** That is when the
     scorer's inclusion test gives the same answer for both arms' views at every position
     the labeller can record: in practice, when the two views are the same view. This is
     computed, not assumed. A small difference between views is not a reason to skip: a ball
     on a touchline can sit in a thin strip for a whole passage of play.
  3. Every other frame is **unresolved** until labelled. Unresolved frames are labelled in
     descending order of how much the views differ (the area inside exactly one view over
     the area inside either). The order is only an order.
  4. **Bounds, not guesses.** Nothing is imputed. An unlabelled frame keeps its game and
     its block, and could still turn out unscored, scored and the same for both arms, a
     win or a loss (a skipped frame only the first two). Labelling may stop early in two
     cases, each defined on one named completion of the unlabelled frames:
     - *Adopted early:* the whole rule of step 6 holds on the **least favourable
       completion**: every unresolved frame is a scored loss in its own game and block.
       That gives the smallest net in every game and block, and the block test's p-value
       can only fall as a block's net rises. Each condition is then checked at its own worst
       denominator: the pooled floor with every skipped unlabelled frame counted as scored,
       and each game's guard with none of them counted.
     - *Not adopted, stop:* the rule of step 6 fails on the **most favourable completion**:
       every unresolved frame is a scored win and every skipped unlabelled frame is
       unscored. No further label can make the arm adopted.
     - Otherwise the next unresolved frame is labelled. "Dropped" is told from
       "inconclusive" on the most favourable completion too, so an arm is never called
       dropped on frames that were not labelled.
  5. **Test.** The pooled difference is (wins − losses) / scored frames. Its p-value comes
     from a sign-flip test over fixed 2-minute blocks of game time within each game: every
     frame in a block flips together (100,000 flips, fixed seed). The blocks are fixed in
     the manifest before any label. Frames 20 s apart in one possession are not independent,
     and blocks allow for that.
  6. **Three outcomes.**
     - *Adopted:* the difference is at least +0.03, p < .05 with the arm ahead, no deciding
       game is lower by more than 0.08, and S1 to S9 are met.
     - *Dropped:* the upper end of the 95% block-bootstrap interval of the difference is
       below +0.03, or a guard fails.
     - *Inconclusive:* neither. The arm is not adopted and is recorded as inconclusive, not
       as failed. It can be tested again only on frames it has not been scored on.
  7. **A framing or cost change (E2, E9) adopts on non-inferiority instead.** Its purpose is
     smoothness or run time, not in-frame share.
     - *Adopted:* the lower end of the 95% block-bootstrap interval of the difference is
       −0.05 or above, S1 to S9 are met, **and the arm delivers what it is for, by a margin
       declared before it runs** (Orchestrator, 2026-12-06). An arm may not give up in-frame
       share for nothing.
       - E2's margin: quick reversals (S4), counted over all deciding games together, are
         at most half the base's. S4's own limit already asks for this game by game; the
         pooled count is the one that must show a real fall.
       - E9's margin: detection time per game is at least a quarter lower than the
         full-frame chain's on the reference laptop. Otherwise the full-frame chain stays.
       - Any other arm judged this way names its measure and margin in EXPERIMENTS first.
     - *Dropped:* the upper end is below 0, a guard fails, or the declared margin is missed.
     - *Inconclusive:* neither.
     - How it behaves at 350 scored frames (normal approximation, computed here; the arms
       differ on 5% / 10% / 20% of frames):

       | True difference | Adopted |
       |---|---|
       | 0 | 99% / 84% / 55% |
       | −0.03 | 39% / 22% / 13% |
       | −0.05 | 2.5% |

     - The margin is −0.05 because the working set cannot resolve less: showing −0.02 would
       take 1,000 to 2,000 scored frames. A change that truly costs 3 points can therefore get
       through. Two things bound that risk: S1 to S9 must be met, and the finalist's level
       is read on the confirmation set.

  - **What the working set can see.** The chain is far below the bar (0.51 and 0.77 on the
    fit games' hard frames; section 3.2), so the steps that matter are large. The test is
    sized for those, and Mark's time is not spent on resolving +0.03.

    | True gain | Chance the test adopts, 350 scored frames (arms differ on 15% / 20% / 30% of frames) |
    |---|---|
    | +0.03 | 26% / 21% / 15% |
    | +0.05 | 64% / 51% / 36% |
    | +0.08 | 97% / 91% / 76% |
    | +0.10 | 100% / 99% / 92% |

    Computed here for the exact sign test on independent frames, with the +0.03 floor; the
    block test can only be weaker. A step worth +0.08 or more is found. A step worth +0.03
    is usually called inconclusive, and that is accepted.
  - **The per-game guard.** With about 87 scored working frames a game, a guard at −0.05
    would trip on noise: a game with 17 discordant frames and no true difference shows a
    net of −5 or worse 17% of the time. At −0.08 (a net of −7 or worse) it is 7%. The guard
    is −0.08. An arm that truly gains +0.08 on every game trips it less than once in a
    thousand.
  - **The comparison family, fixed now.** Each arm is named before it runs and is compared
    with one comparator: the base as it stands after the earlier decisions. No step picks
    the better of two arms on these frames. Where two builds answer one question (E0b's two
    settings; E8 and E8b), the first is the named arm and the second runs only if the first
    is not adopted, at p < .025. Routing between experiments uses E0, which reads other
    frames. With about ten comparisons at p < .05 each, a false adoption somewhere is
    likely. Each adoption must also meet the guards, so a false one costs little, and the
    confirmation set is what protects the level.
- **Confirmation: one frozen finalist, read once.** A finalist is the base plus the adopted
  steps, frozen (code, settings, digests) and recorded in EXPERIMENTS before any
  confirmation frame is labelled.
  - The gate needs 476 of about 528 scored frames. The chance of passing is 49% at a true
    rate of 0.90, 95% at 0.92 and 99% at 0.93 (checked here and by the review). The aim is a
    chain truly at **0.93** on this benchmark.
  - Look 1, batch 3 (about 175 scored): ready at 0.949 or more (166 of 175); not ready at
    0.869 or less (152 of 175).
  - Look 2, batches 3 and 4 (about 350 scored): ready at 0.911 or more (319 of 350).
  - The run uses the actual scored counts and the same proportions. S1 to S9 must be met on
    every deciding game.

    | True rate on the benchmark | Declared ready | Looks, on average |
    |---|---|---|
    | 0.86 | 0.2% | 1.3 |
    | 0.88 | 4% | 1.6 |
    | 0.90 | 27% | 1.9 |
    | 0.92 | 76% | 1.9 |
    | 0.93 | 92% | 1.8 |
    | 0.95 | 99.9% | 1.4 |

    Exact binomial arithmetic for independent frames, computed here. The threshold sits
    below 0.93 on purpose: a rule that asked for an observed 0.93 would turn away a chain
    truly at 0.93 four times in ten. The price is that a chain truly at 0.90 is declared
    ready 27% of the time; the gate then decides, and the gate is the release test.
  - A finalist that is not ready has spent the confirmation set. A second finalist needs
    new frames and a new ask, through the Orchestrator.
- **Known bias.** The detectors trained on labelled frames from three of the four deciding
  games; Lakefront SC Sullivan 06.06 is the one they have not seen (gate-branch EXPERIMENTS,
  B's training list). Levels here are therefore optimistic, and Sullivan's row is always
  printed alone. Paired differences are less exposed, but not immune: an arm can gain more
  than the base from a familiar venue. Selectors are scored with the scored game left out.
  The gate gives the level.
- **Candidates: what exists (server, read 2026-12-06).** The product detects on one frame in
  four (`ball_detect.py:87-93`). Results are reported per detector and per frame step, never
  pooled across them. Everything that exists today comes from the current heatmap model,
  whose chain is not the clean one, so all of it is screen material.

  | Game | One frame in four, current heatmap checkpoint | One frame in eight, earlier checkpoint (July) | Clean chain, one frame in four |
  |---|---|---|---|
  | Fairport 05.30 | Yes: `camfollow/fop/dumps/fair0530_hn4s4`, active play | Yes | No |
  | Lakefront SC Sullivan 06.06 | No | Yes | No |
  | Fairport 05.28 | No | Yes | No |
  | Hilton 06.08 | No | No | No |
  | BU15 06.07 (reported only) | Not found | Yes | No |

  - The Fairport 05.30 dump names a copy of the game, not the game. Its two ranges end on
    the same frames as that game's active play and start 300 frames earlier. That suggests
    the game and does not prove it: before first use, the copy's segment files are checked
    against the game's by size and hash, and the dump is not used if they differ.
  - The fit-game chains in `gate/b_arm/work_hn4_*` ran at one frame in eight (`b_arm.log`)
    and keep the trajectory and camera path, not the candidates.
  - One frame in eight is about 0.4 s apart: a ball at 36 m/s moves 15 m between samples.
    That supports sampled candidate coverage, not short tracks or a per-step speed gate.
  - **So nothing can be adopted today.** E0 and E0b run as screens on what exists. Deciding
    comparisons wait for the clean chain's one-in-four runs on all four deciding games,
    queued behind the gate (no GPU before the gate finishes; Orchestrator, 2026-12-06).

---

## 7. Experiment plan

All on the development benchmark. CPU unless stated. Each experiment is recorded in
EXPERIMENTS with its arm, comparator, frames, metric and rule before it runs.

- Each row has one prerequisite and one decision rule. When a rule cannot be evaluated
  because the sample is too small, the result is "not decided" and the default order goes on.
- Only the deciding games can satisfy a prerequisite or a rule. BU15's rows are printed and
  change nothing: no route, no setting, no veto.
- A deciding run stops with a non-zero exit when a guard value is missing or violated, when
  the baseline has not been frozen, or when an input does not match its record (project
  rule: in automated chains, warnings do not exist).
- No experiment asks for a label until both of its arms have run (section 6).

### 7.1 E0: where the frames are lost

A screen. It orders the work and adopts nothing. It uses the hard-frame labels that already
exist on the deciding games, so it costs Mark nothing. It runs first on the candidates that
exist today, and again on the clean chain's candidates when they exist.

Each reading is defined so that its conclusion follows from it.

1. **What real candidates and today's planner can reach.** A construction, not a ceiling.
   - Each game's clicks are split in time order into two folds, odd and even.
   - For one fold, the candidate nearest each click (within 60 px, at the nearest sampled
     frame) is given to the shipped search as an anchor (`rerank(anchors=...)`). Where no
     candidate is that near, no anchor is given. Search, smoother and planner are otherwise
     the shipped ones.
   - The path is scored in frame on the other fold's clicks only. Then the folds swap, and
     the two scores are pooled.
   - *Allowed conclusion:* if the lower end of the 95% interval is 0.90 or more, these
     candidates and this planner can reach 0.90, so neither detection nor planning caps the
     result. If it is lower, nothing follows from this reading alone: hints 20 s apart may
     simply be too sparse.
2. **Detection gaps.** After a time Δt a ball is no farther from where it was clicked than
   it can travel at 36 m/s (section 4.4), taken through the camera model at its most
   generous for that place. A click has a gap of at least 1 s when no candidate lies within
   that reach on any sampled frame from 0.5 s before it to 0.5 s after. For that second the
   ball was not among the candidates: that follows from the speed limit, not from a guess
   about which candidate is the ball.
   - *Reading:* the share of scored clicks that the chain misses and that have such a gap.
   - *Allowed conclusion:* detection lost the ball for at least a second at those clicks.
     It is a floor: the reach grows by 36 m each second, so sparse clicks cannot show a
     longer gap, and a camera can stay on a ball through a short one. Whether detection
     limits the result is E0c's question.
3. **What the smoother and the planner lose.**
   - With no labels, over every active-play frame: how often the planner's view contains its
     own target, overall and by the target's speed.
   - At the clicks of reading 1 where the anchored candidate is within 60 px of the click:
     how often the smoothed trajectory is still within 60 px, and how often the view then
     contains the click.
   - These two readings describe. Only a human path through the planner isolates what the
     planner loses, and that needs dense truth: E0c below.
4. **The actual chain's misses, by the first stage that lost the ball.** At each missed
   click: no candidate within 60 px; a candidate but no short track through it; a track but
   the path elsewhere; the trajectory within 60 px but the view elsewhere.
   - This says where the information was lost. It does not say that fixing that stage
     recovers the frame.
   - Association misses are split: **cap-blocked**, a short-dwell distractor, a moving wrong
     track, or a path hopping between unrelated peaks. Cap-blocked is counted from the
     search's own state in an instrumented replay: the frozen exit point, the frames elapsed,
     the cap in force, and whether a cone exception applied. Distance from the path alone
     does not show that the cap caused a miss.
   - Also reported: labels outside the field lines, split into on the ground and in the air,
     and the base chain's S1 to S9.

**Routing.** It needs at least 100 scored hard-frame clicks on deciding games with
one-in-four candidates; otherwise it is not decided and the default order stands.

| Reading | Threshold | Effect |
|---|---|---|
| 2: missed with a detection gap of 1 s or more | 0.10 or more of scored clicks | E0c is put to Mark. E5 runs before E1 only if E0c confirms it |
| 3: the planner's view does not contain its own target | 0.10 or more of frames | E2 runs before E1. E0c is put to Mark |
| Otherwise | | Default order: E0b, E1, E2, then the rest. E0c is not asked for |

Hard-frame clicks are not a share of time, so these thresholds order work and state no
level. Reordering costs nothing that cannot be undone: every experiment still runs under its
own rule.

**E0c: the isolation, on dense human truth.** Run only when the table above calls for it,
and only if Mark agrees to the labels.

- **Truth.** 12 segments of 10 s, drawn uniformly at random (seed 0) from the active play of
  one deciding game that has one-in-four candidates. A person labels every eighth source
  frame (0.4 s apart): 25 frames a segment, 300 in all, about 21 minutes. The human path is
  the straight line between consecutive ball labels; a frame labelled not visible breaks
  it. Segment and frame ids go in the manifest before any chain output is read.
- **Three replays**, each through the unchanged smoother, planner and scorer, scored on the
  labelled frames after the first 2 s of each segment (the planner needs a run-in):
  - (a) *the human path.* Nothing is detected or chosen. What is lost here is lost by the
    smoother and the planner.
  - (b) *the right candidate.* At each sampled frame, the candidate nearest the human
    position if it is within 60 px, otherwise nothing. No search. Identity is fixed by the
    person at every sampled frame, so nothing is spliced.
  - (c) *the actual chain.*
- **Allowed conclusions.**
  - 1 − (a) is what today's smoother and planner lose on a perfect track. It is the
    planner's share, and only this reading gives it.
  - (a) − (b) is what missing candidates cost when every choice is right and the shipped
    smoother fills the gaps. A better filler could recover part of it, so it is an upper
    reading of detection's share. Its lower reading is the part that falls in blackouts of
    4 s or more, measured directly here: runs of sampled frames with no candidate within
    60 px of the human position. Four seconds is a declared line: longer than a track is
    expected to coast in open play. Detection is called the limit only when that lower
    reading is 0.10 or more.
  - (b) − (c) is what association loses.
- **Precision.** Intervals come from resampling whole segments. Twelve segments separate a
  share near 0.10 from one near 0.30 and little finer. That is enough to order the work,
  which is all it is used for.

### 7.2 The experiments

The common prerequisite of every deciding comparison is the clean chain's one-in-four
candidates on all four deciding games (section 6). "Section 6" in the rule column means its
three-outcome rule with all guards.

| # | Arm, and its comparator | Prerequisite | Decision rule | Not decided when |
|---|---|---|---|---|
| E0b | The shipped search replayed with the re-acquisition cap off (`reacq_cap_max_m = 0`), against the base. This is a replay of `rerank` with one field changed: the product step does not expose the field. A second build that also sets `reacq_dist_w = 0` runs only if the first is not adopted, at p < .025 | E0 has run | Section 6 | Fewer than 300 scored working frames |
| E1 | Track evidence (origin, alibi, local dwell, region) as priors in the existing search, against the base as it stands after E0b | E0b is decided | Section 6 | As above |
| E2 | The offline planner (section 4.8) on the base's trajectories, against the base's planner | E0 has run | Section 6's non-inferiority rule with its declared margin (hunting halved) and the whole S table, absolute limits included, and under 0.05 h per game on the laptop | As above |
| E3 | The play-state model (eligibility while out, restart regions, kickoff anchors), against the base | E1 is adopted | On the boundary subset: a gain of +0.08 or more with p < .05. Pooled: the lower end of the 95% interval at −0.03 or above. Guards as in section 6 | Fewer than 40 scored subset frames |
| E4a | The speed cap and the flight fit, measured alone on human labels. No rendered arm | 20 flights exist, or Mark agrees to the clicks for them | Both: no human-labelled ground step above 36 m/s; and the flight fit's median landing error is 8 m or less and below the launch cone's on the same flights, with failed fits kept in at their error | Fewer than 20 flights with a human-judged landing |
| E4 | The ground, air and above-view motion model with the cap, in the chain, against the base | E1 is decided, and E4a has not failed | Section 6, and no human-labelled step on a deciding game is forbidden by the model | Fewer than 300 scored working frames |
| E5 | More candidates where the track is uncertain, against the base. The named recipe is the per-region quota of section 4.3. One further recipe (backfill on skipped frames, or apron and corridor tiles on GPU), named before it runs, only if the quota is not adopted, at p < .025 | E1 is decided, or earlier if E0c confirms detection as the limit | Section 6. Candidate coverage on labelled frames is reported and decides nothing | As above |
| E6 | Widen on uncertainty and on two hypotheses, one setting named before the run, against the base | E1 is adopted | Section 6. S7 is the cap on widening | As above |
| E7 | Players as track evidence and as the fallback target, against the base. GPU person pass | E1 is decided | Section 6, and at most 0.25 h per game | As above |
| E8 | A path over tracks replacing the point search, against the base. E8b, the second design's per-hypothesis filter, runs only if E8 is not adopted, at p < .025 | E1 is adopted | Section 6 | As above |
| E9 | A tile and frame-step recipe for the finalist, from at most three recipes named before the run, against the full-frame chain | Every other step is decided | The cheapest recipe that meets section 6's non-inferiority rule with its declared margin (detection time a quarter lower). It is frozen into the finalist before confirmation | As above |
| N1 to N6 | Section 5 | E1 and E2 are decided | As stated there. They are pilots | As stated there |

- **E3's subset** is the working-set frames already labelled when E3 starts whose click is on
  or outside the human-set outline. Its frame ids are written to the manifest from the labels
  and the outline alone, before either arm is scored. Frames labelled later do not join.
- **E4a's flights** are named by a person (take-off, landing and the frames between) and
  their ids are locked before either predictor is read. Steps in the air are left out of the
  speed check: one camera's clicks do not give the true speed of a ball in the air.
  - What the speed check can show: with no violation in n steps, the true rate is below 3/n
    at 95%. Bounding it at 0.5% would take about 600 independent steps, which is not asked
    for. So the check can expose a bad cap. It cannot certify a good one; the cap rests on
    the published kick speeds of section 4.4.
  - If E4a is not decided for lack of flights, E4 may still be adopted on its own rule. The
    adoption then records that the cap rests on the published speeds alone.
- **E9 chooses nothing on a gate game.** The earlier tile-policy record chose its setting on
  a gate game; that rule is not used here.

### 7.3 To the gate

1. The finalist is the base plus the adopted steps, with E9's recipe. It is frozen (code,
   settings, digests) and recorded in EXPERIMENTS.
2. The confirmation set is labelled and read once (section 6).
3. If the finalist is ready, it is recorded as a new gate arm before it is scored on any gate
   game, and the unchanged gate is run once: pooled in-frame of 0.90 or more, with S1 to S9
   within limits, and then Mark's side-by-side check.
4. Every adoption goes to the next model's chain, never to the running gate.

---

## 8. Gate integrity and provenance

**Gate and held-out truth.**

- No parameter, prior, threshold or choice between arms here was fitted to, or taken from a
  measurement on, the truth of Spencerport gold 2 05.31, Niagara Falls 07.12, Chili Vortex
  07.06 or Irondequoit 06.15.
- Where each number in the design comes from:

  | Number | Source |
  |---|---|
  | Speed cap, 36 m/s | Published kick speeds (section 4.4) |
  | Gravity, drag, rolling and rebound values | Physics and the standard ball tests (section 4.4) |
  | Restart places | The Laws of the Game (section 4.5) |
  | Restart widths and timings, speed priors, track and path weights | Fitted on human labels of non-gate games, recorded before use |
  | S1 to S9 | Declared here; baselines frozen on the deciding games (section 4.9) |
  | Adoption, confirmation and routing thresholds | Declared here from arithmetic (section 6, section 7) |
  | The shipped search's own constants | Set earlier, partly on held-out games (section 2.3). Kept only inside the fixed base that arms are compared with |

- Earlier records measured on held-out games are cited as history: what was tried, and why
  the shipped base looks as it does (sections 2.3 and 4.11). Draft 2 took two things from
  them, the first restart priors and the tile rule of an earlier record. Both are gone: the
  priors start from the Laws (section 4.5), and the tile recipe is chosen on development
  games (E9).
- Section 3.1 quotes one information-only gate reading for motivation, already recorded in
  EXP-GATE-SPC-CHECK. Nothing is set from it. The same direction shows on the fit games
  (section 3.2).
- A chain that reaches the gate is a new arm, recorded before it is scored, and the gate is
  run on it once, unchanged.

**Venues.**

- BU15 06.07, one of the two fit games, looks to be at the same park as the Chili Vortex
  gate game (section 6, found 2026-12-06 after section 3.2 was written). Section 3.2 read
  miss shares and distances there; it fitted nothing. BU15 is reported only: no
  prerequisite, route, setting or veto in section 7 can read it.
- That reduces venue overlap and does not remove it. The detectors' training list also
  holds BU15 06.07, Lakefront home 06.07, Lakefront away 06.10 and Pittsford 06.01, which
  all look to be at that park (gate-branch EXPERIMENTS, B's training list). And three of the
  four deciding games are in that training list; Lakefront SC Sullivan 06.06 is the
  exception. This is a seen-venue limit. It is separate from any use of gate truth, of
  which there is none.
- The gate itself stays as written (Orchestrator, 2026-12-06; DECISIONS 2026-12-06). Its rule
  is about truth, not venue; detector training already includes that park; and a home park
  filmed again and again is the real deployment. The Chili Vortex score carries the caveat
  "venue seen in training, labels not".

**Training targets.**

- Every training target traces to a person's verdict. Candidates, tracks, person boxes,
  whistles and physics are inputs. No stage is trained on another model's output.
- Selector v7 does not meet this (section 2.3): its targets are mostly a reference model's
  track. It appears in this document only as the chain that existing screens ran on. No
  adoption rests on a v7 chain, and no deciding run uses one (section 6).
- The clean selectors' targets are a person's labels moved to the nearest candidate within
  2 m in the same frame. The verdict is the person's; the snap chooses among the detector's
  own candidates and adds no other model's opinion.
- Motion-model constants come from published measurements and from human-labelled sequences
  on non-gate games.

## 9. Questions put to the Orchestrator, and the answers (2026-12-06)

| Question | Answer | Where it landed |
|---|---|---|
| Which two games join the fit games, and may Mark be asked for 800 truth labels? | Use the stated rule and write the picks down before any score. Mark agreed to label the 800 after the Niagara Falls and Chili Vortex gate sets | Section 6 |
| How should Mark's labelling time be spent? | Mark: "Just make sure you are asking me for labels that are valuable to you - my time is valuable!" The 1,000 is a ceiling, not the plan | Section 6: nothing new before the screen; a frame is labelled only when its label can change a decision; decisions are sized for large steps; one finalist is confirmed in two batches |
| GPU time for B's dense candidates on the benchmark games | Queued behind the gate's held items; no GPU before the gate finishes | Section 6 |
| Are the S limits acceptable? | Mark: "Use the proposed numbers" | Section 4.9 |
| Should the output show no black at all? | Mark: "Allow a little black". A small declared cap | R8, S8 (5% of the frame) |
| Field size: assumed, entered or estimated? | Designer's call; prefer no extra work for the customer | Section 4.2: assumed, with the flight fit as the estimate if N3 passes |

Still open:
1. Whether 5% is the right size for "a little black". It is a proposal until Mark sees it.
2. The clean chain's one-in-four candidates on all four deciding games, once GPU time is
   free. Until then E0 and E0b are a screen only and nothing can be adopted.
3. S9, the tilt rule (max 15°/s; rate, acceleration and reversals not above baseline). New
   in draft 3. The Orchestrator accepted it as a proposal on 2026-12-06, like the 5% black
   cap, and is telling Mark. It binds until Mark says otherwise.

Ruled by the Orchestrator on draft 3 (2026-12-06):
- The two asks that the agreed 1,000 list frames do not cover (E0c's 300 consecutive frames,
  about 21 minutes; E4a's flights, at most 180 frames, about 13 minutes) go to the
  Orchestrator when their trigger fires, and Mark is asked then.
- The per-game guard of −0.08 (was −0.05) and the framing margin of −0.05 (was −0.02) are
  accepted, with one condition added: an arm adopted on non-inferiority must also deliver
  what it is for by a declared margin (section 6, step 7).

Answered after the venue check (2026-12-06): Mark agreed to the 200 labels on Fairport 05.28,
and the Orchestrator ruled that the gate stays as written (section 8).

Done since draft 1: the venue check (section 6), and the DECISIONS entry of 2026-12-06 for
the relayed quotes and answers.

## 10. Reconciliation with the independent design

A second design was written without sight of this one:
`training/docs/BALL_IN_FRAME_DESIGN_B.md` on `design/ball-in-frame-system-b` (read at
fce65d7d; its author then revised it at 8c857951 after receiving Mark's out-of-bounds
correction, which had been held back from it until its draft was done). After reading this
section its author took several of the kept choices into its own document (610a2264, read
again at 43f98489): the 36 m/s cap, the ray model, this design's S table and the black cap.
**The two are still two designs.** The second keeps a per-hypothesis beam as its association
engine (its B-E1b) and its own benchmark pool (Fairport 05.30, Fairport 05.28, Cleveland
05.09, Lakefront SC Sullivan 06.06 and Upper 90 05.10), and its adoption rule is the one
this draft has moved away from. The table records where the drafts differed and what this
document keeps.

### 10.1 Where the two agree, reached independently

- Association is what limits the chain, and the cause is structural: one path over per-frame
  points with a shared miss state.
- The 60 m re-acquisition rule can block the way back to the ball (section 2.2 item 4).
- The static penalty is a share of the whole game, so an object that sits for seconds is not
  penalised. Evidence must be local in time.
- Physics per motion phase, speeds in metres, air flight with gravity and drag, a far lower
  speed cap than today's.
- The rules of soccer as a state: exit, restart spots, the centre spot after a goal, free
  kicks as a stopped state.
- Players as soft evidence and as the fallback target, at no more than 0.25 h per game.
- An offline L1 camera path with hard limits, the tracker's uncertainty region held in frame,
  widening on uncertainty, and the stoppage hold falling out of the play state.
- The planner decides the view and the renderer executes it.
- A development benchmark of time-uniform human labels on non-gate games, paired tests, and
  limits declared before results.
- "Choose the view directly" as the leading novel idea (N1 here, its novel idea 1).

### 10.2 Where they differ, and what is kept

| Topic | This design | Second design | Kept | Reason |
|---|---|---|---|---|
| Association engine | Short tracks per object, then one exact path over tracks | A beam of several hundred hypotheses, each with its own mode and state, then a backward pass | Tracks plus an exact path, built in steps (E1, then E8). The beam filter is the declared alternative, E8b, run only if E8 is not adopted | The search is exact on the graph of tracks it is given, so a miss can be traced to a step: the ball had no track, or its track lost on cost. It is not a guarantee: track building can already have dropped the ball, and E0 reports how often. A beam can prune the ball's hypothesis during a long gap, which is the failure being fixed. Neither engine is shown to be better; only E8 and E8b on the benchmark can say. The beam handles depth along the ray in flight more naturally, so its mode set is adopted |
| Mode set | Ground, air, held | Adds above-view and dead-ball modes | The second design's | A ball over the top of the panorama should coast without penalty. Both were missing here |
| First step after the screen | Track evidence as priors (code) | The cap off: `reacq_cap_max_m = 0` | The second design's, as E0b | It is a small replay of the shipped search with one field changed (the product step does not expose the field), and it tests the one mechanism both designs found |
| First experiment | Draft 2: three ceilings and a wrong-track classification | A mechanism miss table, label geography, baseline co-metrics | The second design's table, with this design's readings redefined (section 7.1) | Draft 2 claimed its oracle-path reading showed whether detection caps the result. It did not: a low reading could equally come from the planner's lag or from the way tracks were picked at sparse clicks. E0 is now a screen that only orders work, and the isolation is E0c, on dense human truth |
| Speed cap | 36 m/s | 30 m/s | 36 m/s | U-19 first-team kicks average 30.9 m/s (Rađa et al.), so 30 would forbid real kicks from older teams. A cap that is slightly high costs little, because depth noise dominates the gate. That mean is a reason to sit above 30; it does not prove 36 bounds the fastest kick. E4a can expose a cap that is too low and cannot certify one |
| Geometry on the ground | One ray model everywhere, replacing the flat homography | Rays for the camera pose and for flight; the homography on the ground, described as equal to the ray model inside the outline | One ray model | They are not equal: under the renderer's projection the outline's straight edges miss the true lines by up to 42 and 92 px on the two fit games (section 2.2 item 11) |
| The ball while out of play | Followed as far as it travels; a new track may start only in the apron or at a restart spot | Draft: followed by no hypothesis, camera holds. Revised after Mark's correction to match | Followed | Mark labels the out-of-bounds ball "ball" and those frames are scored |
| Smoothness limits | Max pan 45°/s, the rest against the current planner's baseline | Stricter and all absolute: max pan 30°/s, p95 12°/s, at most 2 reversals a minute | This design's numbers | Mark: "Use the proposed numbers", given for this design's table. Near-touchline play can exceed 30°/s of ball motion at this camera. The second design's limits are reported beside them in E2, with its jitter measure. Tilt now has a binding rule of its own (S9) |
| Tightness guard | S7: the view may not simply stay wide | None | S7 kept | Without it, widening buys in-frame share |
| Black | At most 5% of the frame | None at all | 5% | Mark: "Allow a little black" |
| Vertical framing | Left in the renderer | Moved into the planner | The second design's | The planned view should be the scored and rendered view. It is also why tilt needs a binding limit |
| Benchmark | 4 deciding games, 800 list frames, split into a working set and a confirmation set | 5 games in its own pool, 1,000 labels, one set | This design's | Mark agreed to the frames. The two pools share Fairport 05.30, Fairport 05.28 and Sullivan 06.06 and differ on the rest, so the documents do not share a benchmark. A fifth game would sharpen the tests a little; it would not make +0.03 resolvable, and Mark's time is not spent on that |
| Benchmark guards | Venue rule | Also excludes same-opponent siblings of gate and held-out games; a 0.93 target before a gate attempt | The second design's, added | Each closes a gap this design had. Its lag-1 independence check is replaced by a block test fixed in advance (section 6): a check on one arm's misses does not show that paired differences are independent |
| Adoption rule | Draft 1: +0.05 | +0.03 with p < .05, no game lower by more than 0.05; non-inferiority at −0.02 for framing | Three outcomes; +0.03 floor with a block test; per-game guard −0.08; framing margin −0.05 (section 6) | The second design's thresholds were taken in draft 2. At this benchmark's size they could not be decided as written: the per-game guard tripped on noise one time in six, and −0.02 needed several times the frames. Each change carries its arithmetic |
| Candidate quota per region | Yes | Not addressed | Kept as a recipe to test (E5) | The reason is the shared list of 20 places. An earlier record saw a wider region hurt the chain without isolating the cause, so the quota is tested, not assumed |
| Track handed to the planner | Position, uncertainty, state, second hypothesis | A posterior mixture per frame | This design's row format, carrying the same content | One row per frame keeps `trajectory.json` readable. Two hypotheses cover the two-place case and cannot carry three or more plausible places; then the row reports the best two and a wide uncertainty, and the planner goes wide |
| Novel ideas | View search, whistles, gravity as the ruler, track health | View search, out-of-view apex, shadows, audio kicks, the player convergence point as fallback, sweeps over all hypotheses | N1 to N5 as pilots; the rest placed or deferred | Shadows (N6) and audio kicks are deferred: each needs truth that is not asked for. The convergence point is the fallback target of section 4.6, tested in E7. Sweeps over live hypotheses are part of the tile recipes of E5 and E9 |

### 10.3 Not settled by either document

- How many real misses the 60 m lock-in explains. On the fit games the wrong track was a
  median 47 to 57 m from the ball and moving (section 3.2), which is under the cap. E0 counts
  it from the search's own state before E0b is read.
- Which association engine is better. The documents disagree and neither has evidence.
- Clean one-in-four candidates do not exist yet for any deciding game (both designs checked
  the server on 2026-12-06).
- Neither design re-read every source it cites. Section 4.1 marks which were re-read here.

## 11. What changed in draft 3 (2026-12-06)

An independent review of draft 2 (ad57f8bb) returned "no-go" with eight blocking findings and
two lesser ones. All ten are addressed here.

| # | Finding | What changed | Where |
|---|---|---|---|
| 1 | Skipping frames whose views differ a little could reverse a result: a ball can sit in the thin strip between two views | A frame is skipped only when the two views are identical to the scorer. All others are unresolved until labelled. The size of the difference only orders the labelling | Section 6 |
| 2 | The early stop ignored games and denominators | Early stops are defined on the least and the most favourable completion, with every unlabelled frame kept in its game and block | Section 6 |
| 3 | E0 could not show that detection caps the result | E0 is a screen that orders work, with each reading's allowed conclusion stated. The isolation is E0c: a human path, the right candidate and the actual chain through the same planner, on dense human truth, asked for only if the screen points away from association | Section 7.1 |
| 4 | Held-out results entered the design: restart priors from an earlier record, and a tile rule chosen on a gate game | Restart places come from the Laws of the Game and their widths from non-gate labels. The tile recipe is chosen on development games and frozen before the gate. The shipped search's constants are named as partly held-out-tuned and kept only inside the fixed base | Sections 2.3, 4.5, 7.2 (E9), 8 |
| 5 | Selector v7 was called human-trained | It is described as it was built: a reference model's track snapped to candidates. No decision runs on a v7 chain. Deciding chains pin a clean detector and selector by digest | Sections 2.3, 3.2, 6, 8 |
| 6 | Rules that could disagree; a reported-only game steering the work | One prerequisite and one rule per experiment, with a stated "not decided". Only deciding games can satisfy either. E3's subset and E4a's flights are fixed from human labels before any arm is read | Section 7 |
| 7 | The same frames chose every step and then confirmed the result | A working set for comparisons and an untouched confirmation set read once for one frozen finalist. Comparators are fixed; no step picks the better of two arms | Section 6 |
| 8 | Tilt was promised a limit and given none; guards could be skipped | S9 binds tilt. Baselines are frozen per game before any challenger. A missing or violated guard stops the run | Section 4.9 |
| 9 | Too little power for +0.03; "failed" and "inconclusive" mixed; independence assumed | The working set is sized for steps of +0.08 or more, with the power table recomputed. Three outcomes. A block test fixed before labels. The readiness rule now passes a chain truly at 0.93 nine times in ten (it was six) | Section 6 |
| 10 | Frame identity not enforced; clicks outside the agreement | A manifest binds game, frames, guard, seed, detector and frame step, and a mismatch stops the run. The two draws are named as different. E0c's and E4a's clicks are separate asks | Sections 6, 7 |

Also corrected: section 2's description of the smoother, the planner's widening and the speed
bound; the synthetic clip is called an example, not a reproduction; E0b is a replay, not a
product setting; section 10 no longer says the two designs have become one.
