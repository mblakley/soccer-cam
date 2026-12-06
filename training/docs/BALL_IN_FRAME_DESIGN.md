# Ball-in-frame system design

*Draft 2, 2026-12-06, reconciled with an independent second design (section 10). Design only:
no code, no model, no gate arm is changed by this document.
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
  - E0: three ceilings on a development benchmark of four non-gate games. It says whether
    association or detection caps the result before anything is built.
  - E0b: one setting that removes the 60 m re-acquisition cap. A second, independent design
    found that this cap can lock the track on a distractor, and it was reproduced here on a
    synthetic clip.
- **Second design.** Written without sight of this one. The two agree on the diagnosis and on
  nearly all of the design. Section 10 lists the differences and what was kept.
- **Gate integrity.** Nothing here was fitted to gate truth. Every number that shapes a
  parameter comes from non-gate games. A design that reaches the gate is a new pre-declared arm.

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
| Smoother (`ball_tracker.py::kalman_smooth`, `:379-442`) | Constant-velocity Kalman smoother over the chosen path | None | One model for every situation | Fills every frame inside the track span with a position (`ball_select.py:258-261`) | None |
| `plan_camera` (`inference/camera_planner.py`) | Follows the trajectory with a causal smoothing filter, a velocity lead and a zoom curve (`:102-158`) | Only to read field depth for zoom (`steps/plan_camera.py:44-57`) | None | Each frame starts from the previous camera state, but nothing limits speed or acceleration | None |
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
   48.7 m/s (175 km/h). The hard cut is three times that plus noise: about 146 m/s.
   Section 4.4 compares this with measured kick speeds.
4. **A lost track cannot return across the field.** Re-acquisition farther than
   `min(2.5 m × frames + 8 m, 60 m)` from where the track was lost is forbidden unless it lands
   in an out-of-bounds or aerial cone (`:723-752`). That is right when the track was on the
   ball. When the track was on a distractor more than 60 m from the ball, the same rule blocks
   the way back. The second design found this independently, and it was reproduced here on a
   synthetic clip through the shipped `rerank` with `ball_select`'s settings (2026-12-06):

   | Setting | Ball (p = .60) first selected |
   |---|---|
   | Shipped; a distractor (p = .30) held 80 m from the ball | After 90 steps on the distractor, once the ball had drifted to 62 m from it |
   | `reacq_cap_max_m = 0`, same clip | At once |
   | Shipped; distractor 40 m from the ball | At once |

   *It is a mechanism, not yet a count: how many real misses it explains is measured in E0.*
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
   detection. The planner widens only on `null` (`camera_planner.py:147-155`).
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

Depth-aware measurement noise (EXP-BALL-32), the out-of-bounds pin (EXP-BALL-35, Spencerport
.782 → .839), restart spots (EXP-BALL-35b), holding near the loss point (EXP-BALL-39, +.031),
static persistence (the dominant lever of the early tracker), the listwise selector trained on
human labels, and the planner/renderer split. The design keeps each as a term in a fuller
model. None is discarded.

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
from `gate/b_arm/` on the server). Three caveats: these labels were collected on hard frames,
so the levels are not shares of time; v7 was trained on both games; and the detector here is
the heatmap model, not B.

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
  cannot push an in-field ball off the list. This is the mechanism EXP-BALL-38 found: junk
  filled the list before selection ran.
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
  point and time. With no detections in flight (EXP-BALL-40's long punts) it still gives a
  landing corridor from the launch, which is what the camera needs.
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
- Measured re-entry in EXP-BALL-35 (4 measurable exits): a median 7 to 12 m from the
  extrapolated crossing (p90 15 m), after 7 to 20 s. These set the first priors and are
  re-measured on the development games.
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
- **Gate.** EXP-BALL-80's arm (c) and its leave-one-game-out re-rank test stand as declared.
  This design adds no second test for the same question.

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

Mark's answer to these limits (relayed 2026-12-06): "Use the proposed numbers". For S8 he
chose "Allow a little black"; 5% is the proposed size of "a little".

**Baseline** is the current planner on the development benchmark, same games and frames.
First reading, from the planner's commands on the two fit games (four halves, 129 min; the
current model + v7 at stride 8; computed here):

| | Value |
|---|---|
| Pan speed p95 / p99 / max | 18 to 20 / 27 to 35 / 43 to 71 °/s |
| Pan acceleration p99 / max | 44 to 48 / 171 to 247 °/s² |
| Whip-pans above 30°/s | 2.9 to 7.2 per 10 min |
| Quick reversals | 11 to 15 per 10 min |
| Zoom rate p99 | 7.2 to 7.6 %/s |
| Frame-to-frame acceleration p99 | 4.4 to 4.9 output px |
| View past the panorama's sides | 3 to 6% of frames |

These came from commands, not rendered views, and from a track with known wrong-track swings.
**The rule is fixed now. The numbers are frozen in EXPERIMENTS once the baseline is recomputed
on the benchmark with the renderer's view, before any new planner is scored.** The absolute
limits (S1, S2, S5, S8) hold whatever the baseline says.

Reported beside them, with no limit: tilt speed, the jitter measure of the second design (RMS
of pan about its 1 s moving average), and how the path fares against the second design's
stricter limits (max pan 30°/s, p95 12°/s, 2 reversals a minute). If Mark's side-by-side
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
| Tracked tiles | **Fits, after association is fixed** | It is the same prediction used to schedule detection. Tiles around a wrong lock would hide the real ball, and EXP-BALL-75 saw windows cost `ball_select` up to 15 points. Sweeps are triggered by track uncertainty and always include the restart regions |
| Backfilling after a miss | **Fits, generalised** | Extra detection (skipped frames, extra tiles) where the track is uncertain: along the landing corridor, at the exit apron. This is the targeted second pass EXP-BALL-38 called for |
| Near/far band routing | **Parked by its own bound** | EXP-BALL-75: under 0.1 s per frame saved on the tracked path. Unrelated to selection misses |
| Matching the reference tool's speed | **A constraint, not an objective here** | R9. Tracked tiles are the route to it, and they need a track that can be trusted first |
| More labels, or the viewport tool | **Adopted narrowly** | One ask: the time-uniform truth set of section 6. The viewport tool is used only if Mark wants to set the smoothness limits by example |
| "Don't reward static" | **Extended** | From a per-cell occupancy to a per-object history (alibi, dwell) |
| "Hold the camera where the ball was when play stopped" | **Adopted** | The out-of-play and stopped rows of section 4.8 |
| Kickoff anchor ("one clear anchor per game") | **Adopted** | Wire the existing `anchors` input from the phases |

### 4.11 Dead ends this design does not repeat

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

Each is optional, has its own small experiment, and enters the main line only by the rules of
section 7.

**N1. Choose the view directly.** Skip "pick the ball, then frame it". Run the path search
over camera positions: about 128 pan bins per detected frame, each scored by the probability
that the ball is inside a view centred there (the sum of candidate and track probabilities in
that window), with the same smoothness limits as transition costs. It optimises the stated
objective directly and does not care which of two nearby candidates is the ball. This is
Mark's "return the frame that it thinks contains the ball", done by search.
- *Experiment:* CPU replay on the development benchmark from saved selector probabilities.
  Compare in-frame share and S1 to S8 with select-then-plan on the same detections. It goes
  on only at +0.03 in-frame or better with all limits met.

**N2. Whistles as play-state evidence.** `phase_detect` already finds whistles in the audio.
A whistle marks a foul, a goal or a kickoff: the stoppages a ball crossing a line does not
announce.
- *Experiment:* on development games, the share of human-marked stoppages with a whistle
  within 2 s, and the false-alarm rate in open play. Worth wiring only above 50% and under one
  false alarm per minute.

**N3. Gravity as the ruler.** The field size is assumed, so all metres carry one unknown
scale. Every clean flight is a measurement of g in those metres. The scale that makes
g = 9.81 calibrates the game with no user input.
- *Experiment:* fit the scale on the detected flights of one development game and compare it
  with the field's size measured from a map. Useful only if the two agree within 5%.

**N4. A track-health signal.** One number per second for "the track may be wrong", from track
evidence alone (weak origin, no players nearby, a competing hypothesis). It drives the widen
and hold behaviour, and in the product it could flag a game for a second look.
- *Experiment:* on development games, how well it separates in-frame from out-of-frame
  seconds (area under the curve). Useful above 0.8.

**N5. Time out of view gives the height** (from the second design). When a ball leaves the top
of the panorama, the time until it comes back fixes its apex under gravity. With the exit ray
that pins the arc after the fact, which is enough offline.
- *Experiment:* on labelled flights that leave the top of the image, landing error with and
  without the apex term. Useful if the median error falls by a quarter.

**N6. The ball's shadow** (Mark's observation in EXP-BALL-40; from the second design). On
sunny games the shadow's ground point and the ball's ray give the height directly.
- *Experiment:* on one sunny development game, the share of labelled flight frames where a
  shadow is found within 3 m of the predicted point. Worth building only above 50%.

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
- **Truth frames: a list, not an ask.** For each game the gate's own draw fixes 200 frames:
  `render_gate truth-set --n 200 --seed 0`, uniformly random over active play. For Fairport
  05.30 and BU15 it is the same draw EXP-BALL-80 step 2 uses, so a label made for either work
  serves both. A seeded shuffle (seed 0) cuts each game's list into four batches of 50; each
  batch is a uniform random sample on its own. Being on the list does not mean being
  labelled. A frame is labelled in the far-ball labeller with no hint, as ball, not visible
  or out of play, and frames are shown shuffled with nothing that tells which arm or rule
  asked for them.
- **Labelling rule: a frame is labelled only when its label can change a decision.** Mark
  (relayed 2026-12-06): "Just make sure you are asking me for labels that are valuable to
  you - my time is valuable!" The 1,000 frames he agreed to (800 on the deciding games, 200
  on BU15) are a ceiling. The plan is the table below, and every ask states its frame count and
  minutes before it is made. Rate: about 14 frames a minute (EXP-BALL-80: 400 in 25 to
  30 min).

  | Decision | Labels it uses | New frames | Mark-minutes |
  |---|---|---|---|
  | Which stage caps the result, and so the order of work (E0 and E0b as a screen) | Hard-frame labels already made on Fairport 05.30 (141 in play) and BU15 (143) | 0 | 0 |
  | S1 to S8 for any arm, E0b's mechanism reading, run time | None: computed from camera paths | 0 | 0 |
  | Adopt or reject an arm against the base (E0b, E1, E3, E4, E6, E7, E8) | List frames where the two arms' views differ and no label exists yet | The count is computed first. 80 if the views differ on 10% of the list, 240 on 30%. Later comparisons reuse earlier labels | 6 to 17 for the first; less after |
  | E0's level thresholds, only if the screen is ambiguous | Batch 1 of each deciding game | At most 200, less what is labelled | At most 14 |
  | Ready for a gate attempt (0.93) | Batches in order until the rule below stops | 200 a look, less what is labelled; 1 to 4 looks | 14 a look; 55 at most |
  | E4a's flight fit | Consecutive labels already made; new ones only below 30 flights | At most 180, outside the lists | At most 13 |

  - **Order (no new label before the screen).** E0 and E0b run first on the labels that
    exist. They say which stage loses the frames: detection (no candidate within 60 px of the
    ball), track building (a candidate but no track), association (a track, but the path is
    elsewhere) or planning (the path is on the ball and the view is not). If detection holds
    half or more of the misses, E5 goes first and no in-frame label is asked for: the labels
    detection work needs are different ones, asked for under that work. The screen is
    ambiguous when no stage holds half and detection holds a quarter or more; only then is
    batch 1 asked for to read E0's thresholds on uniform frames.
  - **What the existing labels can and cannot do.** They were collected on hard frames. They
    can attribute misses to stages and give the direction of an arm's effect on hard frames.
    They cannot give a share of time, a level or an adoption (DECISIONS 2026-12-04). Gate
    labels are used by the gate only.
- **Score.** End to end through the product chain and the renderer's own per-frame view, by
  the gate scorer's code: in-frame share per game and pooled, plus S1 to S8.
- **Comparing arms: disagreement first.** Two arms can differ on a frame only when the ball
  is inside one arm's view and outside the other's. So, before any label:
  1. Both arms run on every deciding game. For each list frame, d is the area inside exactly
     one of the two views divided by the area inside either, by the renderer's projection.
  2. Frames with d below 0.02 are not labelled and count as agreeing. Truth can move the
     comparison there only through a ball in a sliver under 2% of the view. Their number and
     mean d are reported with the result, and any of them labelled for another reason are
     checked as a free audit.
  3. The rest are labelled in descending d, batch 1 frames first among equals, skipping
     frames that already have a label.
  4. Labelling stops early when the decision can no longer change: with b frames for the arm,
     c against and r still unlabelled, it stops once the adoption rule gives the same answer
     with all r counted for the arm and with all r counted against. This stop is exact; it
     adds no error.
  5. The test is the same exact sign test on the discordant frames. The pooled difference is
     (b − c) / n, with n the list size times the share of labelled frames that were scored.
  - If one comparison would need more than 240 new frames, the Orchestrator is asked before
    Mark is.
  - This costs no power: every frame that could be discordant is still labelled. The table
    below is unchanged by it.

  | Scored list frames | Smallest difference detectable (80% power, two-sided 5%) | Interval on a level near .90 |
  |---|---|---|
  | 350 (two games) | 0.06 to 0.075 | ± 0.03 |
  | 525 (three games) | 0.045 to 0.06 | ± 0.026 |
  | 700 (four games) | 0.04 to 0.05 | ± 0.022 |
  | 1,050 (six games) | 0.035 to 0.045 | ± 0.018 |

  The range covers arms that are discordant on 15% to 25% of frames.
  - **Adoption rule** (the second design's, the same as EXP-BALL-80's): pooled difference of
    at least +0.03 with p < .05, no game lower by more than 0.05, and S1 to S8 met. A pure
    framing change adopts on non-inferiority instead: the lower 95% bound of the difference
    is at least −0.02, with the co-metrics met.
  - The benchmark has 80% power only for differences near 0.05. A smaller true gain can fail
    the test. That risk is accepted in exchange for Mark's clicks.
  - **Independence check** (the second design's): list frames are about 20 s apart on
    average. If the lag-1 correlation of the miss indicator between consecutive list frames
    exceeds 0.2, the test becomes a block bootstrap over 2-minute blocks.
- **Levels: batches with a stopping rule.** A level needs a uniform sample, so it is read on
  whole batches: batch 1 of every deciding game, then batch 2, up to four looks. Each look
  adds 200 frames, about 175 scored. The interval at each look is Wilson's at 98.75%
  (z = 2.50), so the four looks together keep 95%.
  - **Before a gate attempt** (the second design's arithmetic, checked here): about 528 gate
    frames are scored and a pass needs 476. The chance of passing is about .5 at a true rate
    of 0.90, .95 at 0.92 and .99 at 0.93. The target is **0.93 pooled on this benchmark**
    with S1 to S8 met.
  - Cleared: the pooled share is at least 0.93 and the interval's lower end is at least 0.90.
    Missed: the interval's upper end is below 0.93. Otherwise the next batch is labelled. At
    the fourth look the share alone decides, as it did before batches.

    | Look | Scored frames | Cleared at | Missed at |
    |---|---|---|---|
    | 1 | 175 | 0.960 or more | 0.880 or less |
    | 2 | 350 | 0.943 or more | 0.894 or less |
    | 3 | 525 | 0.933 or more | 0.901 or less |
    | 4 | 700 | 0.930 or more | below 0.930 |

  - How it behaves (simulated here, 4,000 runs a row): a chain truly at 0.95 clears 99% of
    the time after 1.9 looks on average; at 0.93, 60% after 3.2 looks; at 0.90, 1% after 2.7
    looks; at 0.86 it is stopped after 1.2 looks. A level check is asked for only when an
    arm's paired results make 0.93 plausible.
- **Known bias.** The detectors trained on labelled frames from these games, so levels here
  are optimistic. Paired differences between selection, tracking and planning arms on the same
  candidates are not affected. Selectors are scored leave-one-game-out, as in EXP-BALL-79. The
  gate gives the level.
- **Candidates: what exists (server, read 2026-12-06).** The product detects on one frame in
  four (`ball_detect.py:87-93`). Results are reported per detector and per frame step, never
  pooled across them.

  | Game | One frame in four, current heatmap checkpoint | One frame in eight, earlier checkpoint (July) |
  |---|---|---|
  | Fairport 05.30 | Yes: `camfollow/fop/dumps/fair0530_hn4s4`, active play | Yes |
  | Lakefront SC Sullivan 06.06 | No | Yes |
  | Fairport 05.28 | No | Yes |
  | Hilton 06.08 | No | No |
  | BU15 06.07 (reported only) | Not found | Yes |

  - The Fairport 05.30 dump names a copy of the game, not the game. It is taken as this game
    because its two ranges end on the same frames as that game's active play and start 300
    frames earlier.
  - The fit-game chains in `gate/b_arm/work_hn4_*` ran at one frame in eight (`b_arm.log`)
    and keep the trajectory and camera path, not the candidates.
  - One frame in eight is about 0.4 s apart: a ball at 36 m/s moves 15 m between samples.
    That supports a candidate ceiling and a screen, not short tracks or a per-step speed
    gate. Track-level steps (E0's track ceiling, E1, E4, E8) are adopted only on candidates
    at one frame in four or denser.
  - So before the GPU is free, track-level work can be decided on Fairport 05.30 alone,
    which is one game: it is a screen. Decisions wait for one-in-four runs on Sullivan
    06.06, Fairport 05.28 and Hilton 06.08, queued behind the gate (no GPU before the gate
    finishes; Orchestrator, 2026-12-06).

---

## 7. Experiment plan

All on the development benchmark. CPU unless stated. Each is recorded in EXPERIMENTS with its
metric and threshold before it runs.

**First, and decisive: E0, three ceilings.** No new method. For each scored frame, with
labels as the judge:
1. candidate ceiling: a candidate within 60 px of the ball;
2. track ceiling: a short track (section 4.5 step 1, parameters fixed beforehand) passing
   within 60 px;
3. oracle-path in-frame: the camera planned on the tracks nearest the labels, through today's
   planner;
4. the actual in-frame share.

It also reports, with no threshold of its own:
- each selection miss classified (merged with the second design's table): **cap-blocked** (the
  ball's candidate is beyond the re-acquisition cap from where the path sits), a short-dwell
  distractor (dwell high within ±10 s, whole-game share low), a moving wrong track, or a path
  hopping between unrelated peaks;
- labels outside the field lines, split into on the ground beyond a line and in the air;
- the current chain's S1 to S8.

How it is read:
- **Reads.** (3) − (4) is what better association can win. (1) − (2) is what track building
  loses. 1 − (1) is the detector's share.
- **Thresholds.** Association work (E1) proceeds if (3) ≥ 0.90 and (3) − (4) ≥ 0.10. If
  (3) < 0.90, detection coverage caps the gate: E5 moves first, and the Orchestrator is told
  before more is built. If (1) − (2) exceeds 0.03, short tracks lose too much and E8 builds
  the second design's per-hypothesis filter instead of a path over tracks.
- **When.** First as a screen, on the 284 hard-frame labels that exist and the candidates
  that exist (section 6). The screen attributes the current chain's misses to detection,
  track building, association or planning, sets the order of work, and asks Mark for
  nothing. The thresholds above are read on uniform frames only if the screen is ambiguous,
  or at the first level look, and track-level readings count only on candidates at one frame
  in four. BU15's readings stay a screen for good.
- **Labels.** No experiment below asks for a label until both of its arms have run and the
  frames where their views differ have been counted (section 6).

Every row below also needs the adoption rule of section 6 (p < .05, no game lower by more than
0.05, S1 to S8 met). Thresholds are pooled in-frame differences against the current base.

| # | Experiment | Runs if | Metric and threshold |
|---|---|---|---|
| E0b | One setting, no code (the second design's step): `reacq_cap_max_m = 0`, and a second arm that also sets `reacq_dist_w = 0`, replayed through selection, planning and the scorer | Always, right after E0 | +0.03. Whip-pans (S3) and hunting (S4) not above baseline: the cap was added against far swings (EXP-BALL-39) |
| E1 | Track evidence (origin, alibi, local dwell, region) as priors in the existing search | E0 passes | +0.03 over the better of base and E0b |
| E2 | Offline planner (section 4.8) on the same trajectories as today's | Always (independent of E1) | Non-inferiority (lower 95% bound ≥ −0.02); S1 to S8 all met; under 0.05 h per game on the laptop |
| E3 | Play-state model: eligibility while out, restart regions, kickoff anchors | E1 adopted | +0.08 on truth frames whose ball is on or beyond a field line; pooled not lower |
| E4a | Speed cap and flight fit, measured alone on consecutive human labels: the share of true ball steps the 36 m/s cap would forbid, and the landing error of the flight fit from the first 0.5 s of each flight. If fewer than 30 labelled flights exist, they are asked for first (about 30 flights × 6 clicks) | Always (CPU) | Forbidden true steps ≤ 0.5%; median landing error ≤ 8 m and below the launch cone's on the same flights |
| E4 | Ground, air and above-view motion model with the cap, in the chain | E1 adopted and E4a passes; earlier if E0 finds 10% or more of labels in the air | +0.03; zero I1 violations |
| E5 | Detection where the track is uncertain (backfill, apron and corridor tiles). GPU | E0 shows detection misses of 5% or more with the track nearby | Candidate ceiling +0.03; in-frame +0.03 |
| E6 | Widen on uncertainty and on two hypotheses | E1 adopted | EXP-BALL-80 amendment 3's gate and cap, unchanged |
| E7 | Players as evidence and as fallback. GPU person pass | EXP-BALL-80 (c)'s re-rank test passes | +0.03; at most 0.25 h per game |
| E8 | The full association engine replacing the point search: a path over tracks, or the per-hypothesis filter if E0 says so | E1 adopted and at least 0.05 of E0's (3) − (4) remains | +0.03 over E1 |
| E9 | Tracked tiles on the adopted chain | The chain passes the gate | EXP-BALL-75's rule; DECISIONS 2026-12-05 (e) |
| N1 to N6 | Section 5 | After E1 and E2 | As stated there |

**To the gate.** A gate attempt is requested only at 0.93 pooled on the benchmark with S1 to
S8 met. The chain is then frozen (code, settings, selector digest) and recorded in EXPERIMENTS
as a new arm before it is scored on any gate game. It passes on pooled in-frame ≥ 0.90 with
S1 to S8 within limits, and then Mark's side-by-side check. Every adoption goes to the next
model's chain, never to the running gate.

---

## 8. Gate integrity and provenance

- No parameter, threshold or design choice here was fitted to the truth of Spencerport gold 2
  05.31, Niagara Falls 07.12, Chili Vortex 07.06 or Irondequoit 06.15.
- Section 3.1 quotes one information-only gate reading for motivation, already recorded in
  EXP-GATE-SPC-CHECK. The same direction shows on the fit games (section 3.2), which is where
  the design's numbers come from.
- One of the two fit games, BU15 06.07, looks to be at the same park as the Chili Vortex gate
  game (section 6, found 2026-12-06 after section 3.2 was written). Section 3.2 read miss
  shares and distances there; it fitted nothing. From here on BU15 is reported only and
  enters no decision.
- The gate itself stays as written (Orchestrator, 2026-12-06; DECISIONS 2026-12-06). Its rule
  is about truth, not venue; detector training already includes that park; and a home park
  filmed again and again is the real deployment. The Chili Vortex score carries the caveat
  "venue seen in training, labels not".
- Training targets: human labels only. Candidates, tracks, person boxes, whistles and physics
  are inputs. No stage is trained on another model's output.
- Motion-model constants come from published measurements and from human-labelled sequences on
  non-gate games.
- A chain that reaches the gate is a new pre-declared arm.

## 9. Questions put to the Orchestrator, and the answers (2026-12-06)

| Question | Answer | Where it landed |
|---|---|---|
| Which two games join the fit games, and may Mark be asked for 800 truth labels? | Use the stated rule and write the picks down before any score. Mark agreed to label the 800 after the Niagara Falls and Chili Vortex gate sets | Section 6 |
| How should Mark's labelling time be spent? | Mark: "Just make sure you are asking me for labels that are valuable to you - my time is valuable!" The 1,000 is a ceiling, not the plan | Section 6: nothing new before the screen, comparisons label only frames where the views differ, levels in batches with a stopping rule |
| GPU time for B's dense candidates on the benchmark games | Queued behind the gate's held items; no GPU before the gate finishes | Section 6 |
| Are the S limits acceptable? | Mark: "Use the proposed numbers" | Section 4.9 |
| Should the output show no black at all? | Mark: "Allow a little black". A small declared cap | R8, S8 (5% of the frame) |
| Field size: assumed, entered or estimated? | Designer's call; prefer no extra work for the customer | Section 4.2: assumed, with the flight fit as the estimate if N3 passes |

Still open:
1. Whether 5% is the right size for "a little black". It is a proposal until Mark sees it.
2. Dense candidates on Hilton 06.08, Lakefront SC Sullivan 06.06 and Fairport 05.28, once GPU
   time is free. Until then E0 and E0b are a screen only.

Answered after the venue check (2026-12-06): Mark agreed to the 200 labels on Fairport 05.28,
and the Orchestrator ruled that the gate stays as written (section 8).

Done since draft 1: the venue check (section 6), and the DECISIONS entry of 2026-12-06 for
the relayed quotes and answers.

## 10. Reconciliation with the independent design

A second design was written without sight of this one:
`training/docs/BALL_IN_FRAME_DESIGN_B.md` on `design/ball-in-frame-system-b` (read at
fce65d7d; its author then revised it at 8c857951 after receiving Mark's out-of-bounds
correction, which had been held back from it until its draft was done). After reading this
section its author adopted the kept choices below in its own document (610a2264), so the two
now describe one design. The table records where the drafts differed.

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
- Players as soft evidence and as the fallback target, under EXP-BALL-80's cost rule.
- An offline L1 camera path with hard limits, the tracker's uncertainty region held in frame,
  widening on uncertainty, and the stoppage hold falling out of the play state.
- The planner decides the view and the renderer executes it.
- A development benchmark of time-uniform human labels on non-gate games, paired sign tests,
  and limits declared before results.
- "Choose the view directly" as the leading novel idea (N1 here, its novel idea 1).

### 10.2 Where they differ, and what is kept

| Topic | This design | Second design | Kept | Reason |
|---|---|---|---|---|
| Association engine | Short tracks per object, then one exact path over tracks | A beam of several hundred hypotheses, each with its own mode and state, then a backward pass | Tracks plus an exact path, built in steps (E1, then E8). The beam filter is the declared alternative, chosen by E0's track-building loss | With at most 20 candidates per frame an exact search is affordable, so a miss is a modelling error and can be diagnosed. A beam can also prune the ball's hypothesis during a long gap, which is the failure being fixed. The beam handles depth along the ray in flight more naturally, so its mode set is adopted |
| Mode set | Ground, air, held | Adds above-view and dead-ball modes | The second design's | A ball over the top of the panorama should coast without penalty. Both were missing here |
| First step after the ceilings | Track evidence as priors (code) | One setting, no code: `reacq_cap_max_m = 0` | The second design's, as E0b | It is free, and it tests the one mechanism both designs found and this one reproduced |
| First experiment | Three ceilings and a wrong-track classification | A mechanism miss table, label geography, baseline co-metrics | Both, merged into E0 | The oracle-path ceiling says whether detection caps the result, which the miss table alone cannot |
| Speed cap | 36 m/s | 30 m/s | 36 m/s | U-19 first-team kicks average 30.9 m/s (Rađa et al.), so 30 would forbid real kicks from older teams. A cap that is slightly high costs little, because depth noise dominates the gate. E4a measures it |
| Geometry on the ground | One ray model everywhere, replacing the flat homography | Rays for the camera pose and for flight; the homography on the ground, described as equal to the ray model inside the outline | One ray model | They are not equal: under the renderer's projection the outline's straight edges miss the true lines by up to 42 and 92 px on the two fit games (section 2.2 item 11) |
| The ball while out of play | Followed as far as it travels; a new track may start only in the apron or at a restart spot | Draft: followed by no hypothesis, camera holds. Revised after Mark's correction to match | Followed | Mark labels the out-of-bounds ball "ball" and those frames are scored |
| Smoothness limits | Max pan 45°/s, the rest against the current planner's baseline | Stricter and all absolute: max pan 30°/s, p95 12°/s, at most 2 reversals a minute | This design's numbers | Mark: "Use the proposed numbers", given for this design's table. Near-touchline play can exceed 30°/s of ball motion at this camera. The second design's limits are reported beside them in E2, and its tilt limit (10°/s) and jitter measure are added as reported values |
| Tightness guard | S7: the view may not simply stay wide | None | S7 kept | Without it, widening buys in-frame share |
| Black | At most 5% of the frame | None at all | 5% | Mark: "Allow a little black" |
| Vertical framing | Left in the renderer | Moved into the planner | The second design's | The planned view should be the scored and rendered view |
| Benchmark size | 4 games, 800 labels | 5 games, 1,000 labels | 4 deciding games, 800 labels | Mark agreed to 800. The detectable difference moves from about 0.045 to about 0.04, which changes no decision here. After the venue check both designs report BU15 without letting it decide (section 6), and Mark agreed to 200 more on the game that replaces it. The labels are a ceiling and are asked for only as section 6 sets out |
| Benchmark guards | Venue rule | Also excludes same-opponent siblings of gate and held-out games; an independence check; a 0.93 target before a gate attempt | The second design's, added | Each closes a gap this design had |
| Adoption rule | +0.05 | +0.03 with p < .05, no game lower by more than 0.05; non-inferiority for framing | The second design's | It matches EXP-BALL-80's rule and states the framing case properly |
| Candidate quota per region | Yes | Not addressed | Kept | It is EXP-BALL-38's mechanism, and B's rectangle band needs it |
| Track handed to the planner | Position, uncertainty, state, second hypothesis | A posterior mixture per frame | This design's row format, carrying the same content | One row per frame keeps `trajectory.json` readable; a second hypothesis covers the two-mode case |
| Novel ideas | View search, whistles, gravity as the ruler, track health | View search, out-of-view apex, shadows, audio kicks, sweeps over all hypotheses | The union: N1 to N6 | Each has its own small test |

### 10.3 Not settled by either document

- How many real misses the 60 m lock-in explains. On the fit games the wrong track was a
  median 47 to 57 m from the ball and moving (section 3.2), which is under the cap. E0 counts
  it per game before E0b is read.
- Candidates for Hilton 06.08. The box detector's dense candidates do not exist yet for any
  benchmark game (both designs checked the server on 2026-12-06).
- Neither design re-read every source it cites. Section 4.1 marks which were re-read here.
