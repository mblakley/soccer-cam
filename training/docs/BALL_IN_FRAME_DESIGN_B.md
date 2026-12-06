# Ball in frame: system design B (independent second design)

*2026-12-06. Designer B, working without reading design A (`design/ball-in-frame-system`).
Docs only: no code, no GPU, no server writes. Nothing here was fitted, tuned or designed on the
gate games (Spencerport gold 2 05.31, Niagara Falls 07.12, Chili Vortex 07.06) or on
Irondequoit 06.15. The only gate-game facts used are the five the Orchestrator relayed, for
information. Status: proposal for the Orchestrator and Mark. Experiment ids are left to the
Orchestrator; this doc names its steps B-E0 to B-E5.*

## 0. Summary

**Goal (Mark, 2026-12-06):** broadcast-style footage that follows the ball smoothly and
continuously, with the ball basically always in frame. Release bar: pooled in-frame share
≥ 0.90 over the three gate games. Smooth motion is a required co-metric with limits declared
here (§3.8). The output never shows black outside the panorama.

**What limits us today is the tracker's association logic, not physics or the camera planner.**
The Orchestrator's Spencerport facts say 87 of 115 misses are selection misses: a candidate was
at the ball and the track sat on something static a median 87 m away, while 0 misses were
planning misses. Reading the shipped code, I found a mechanism that produces exactly this, and
confirmed it on a synthetic clip run through the shipped `rerank` (§1.3):
- the Viterbi has a single shared "miss" state, which keeps only the best path's exit point;
- the hard re-acquisition cap (60 m) is measured from that exit point.

Once the best path sits on a distractor, a clearly detected ball more than 60 m away cannot be
re-acquired. It stays out of reach until it drifts within 60 m. A rule meant to stop the *ball*
teleporting ends up protecting the *track's* mistake. A second gap makes this worse: the
static-persistence penalty is a share of the whole game, so an object that sits still for 20 s
gets almost no penalty.

**The design.** It is standard practice, adapted to one panoramic camera:
1. **A per-hypothesis, multi-mode ball filter** in place of the Viterbi with a shared miss state.
   Each hypothesis carries its own physics state, and coasting through a detection gap is a
   property of that hypothesis. Modes: ground (rolling with friction), air (3-D ballistic with
   gravity and drag, using the camera's rays), held/contested near players, out of play with
   rule-based restart spots, and above the panorama. This follows Maksai et al. 2016 and
   Vorobev et al. 2025.
2. **Physics in metres, converted to pixels per frame** through each game's field geometry:
   - a kick cap of 36 m/s, about 1.85 m per source frame at 19.5 fps (the code allows
     2.5 m/f, about 49 m/s, plus a 3× noise gate). The draft had 30 m/s; it was raised on
     reconciliation (§3.1);
   - gravity in the air;
   - rolling deceleration on the ground.
3. **Local-in-time distractor evidence.** Replace the whole-game share with dwell inside a
   sliding window, combined with off-field position and distance from the player cluster.
4. **Player context** from the shipped person model at 1-2 Hz. The cost rule is unchanged
   (≤ 0.25 h per game on the Iris Xe).
5. **A framing controller that solves for the camera path offline**, as the camera-path
   literature does (Grundmann et al. 2011; Gandhi et al. 2014):
   - hard inclusion constraints, so the view never leaves the panorama;
   - hard rate and acceleration limits;
   - containment of the tracker's posterior, not its single best point, so the view widens
     when the tracker is unsure;
   - Mark's stoppage hold.

**Smallest decisive experiment first (§7).** B-E1 is a one-flag CPU ablation of the
re-acquisition cap (`reacq_cap_max_m = 0`) on non-gate dev chains. It tests the lock-in
mechanism before any code is written. The dev benchmark is 1,000 time-uniform truth labels
on five non-gate games (about 880 scored). At 80% power and α = .05 it detects a paired
improvement of about +0.04. The first decision, on the first two labelled dev games (about
340 scored), detects about +0.07. BU15 06.07 shares the Chili gate venue, so it is reported
apart from the decision pool (§6.1). The release-bar arithmetic (§6.3) says the design should reach about
0.93 on dev before a gate attempt.

---

## 1. Goal, measures and evidence

### 1.1 Objectives (fixed by Mark; restated, not changed)
- **O1, in frame.** The share of truth frames whose labelled ball centre projects inside the
  output image through the render's own maps (DECISIONS 2026-12-04). The release bar is a
  pooled ≥ 0.90 over the three gate games.
- **O2, smooth and continuous.** A required co-metric with pre-declared limits (§3.8). Each
  frame's framing starts from the previous frame's framing.
- **O3, no black.** No output pixel samples outside the panorama, on any frame. *(Mark,
  relayed 2026-12-06 after this draft: "Allow a little black", with design A's declared cap,
  proposed at 5%; see §3.8. The inclusion constraint in §3.7 is relaxed to that cap.)*
- Mark's principle (DECISIONS 2026-12-05 (d)): "in the end, I really don't care exactly where
  the ball is, as long as it is within the frame that we render." Every stage below is judged
  by what it does to O1 under O2 and O3.

### 1.2 Evidence I used (gate facts for information only, never fitted)
- Spencerport (gate, information only): 61/176 in frame (.347). Of the 115 misses, 87 were
  selection, 28 detection and 0 planning. In the selection misses the track sat for seconds on
  a near-static distractor a median 87 m from the ball, off-field in 65/87. Only 3/87 involved
  a physically impossible jump. 80/176 ball clicks lie outside the ground polygon. The black
  area is a median 16-17% of the output.
- **Update (2026-12-06, after the draft; EXP-GATE-SPC-CHECK on `fix/gate-verdict-binding`,
  relayed by design A once this design was written).** The polygon is aligned. The 80
  off-outline clicks are the game ball *out of bounds*. Mark: "Those balls are outside of the
  field outline because the ball was kicked out of bounds" and "So it's the game ball, it is
  just coming out of bounds, or coming back in (throw in or corner kick or goal kick)". He
  labelled them "ball", so they are scored and must be in frame.
  - Off-outline alone does not separate the ball from a distractor: the selected point was off
    the outline on 65/87 selection misses but also on 23/61 in-frame frames.
  - Design A's read-only count on the two fit games (hard-frame labels; I did not re-count it)
    found the same pattern: 42/141 and 63/143 human ball labels off the outline, mostly 20-90 px
    beyond the far touchline and end lines.
  - The same entry adds two facts that bear on F1 below: "no re-acquisition jumps more than
    60 m", and the distractor is a median 86.6 m from the ball (p25 68.9 m), so at least
    three quarters of these misses sit beyond the 60 m cap.
- Fit games, non-gate (EXP-BALL-80, the review's measurement on the current detector + v7):
  182/284 in frame. Misses were selection 71, detector 30 and planning 1. The same shape:
  **selection dominates on both gate and non-gate games.**
- Earlier history (EXPERIMENTS):
  - Physics transitions removed 98.6% of raw teleports (EXP-BALL-32).
  - Most flagged "teleports" are aerial balls that leave the camera's vertical field of view
    (EXP-BALL-30).
  - Out-of-bounds pins helped (EXP-BALL-35).
  - Stoppages dominate the frames where neither viewport was right (DECISIONS 2026-07-23 (h)).

### 1.3 Two code findings, one confirmed on a synthetic clip
Read on origin/main 62aea207. The files are `video_grouper/inference/ball_tracker.py` and
`video_grouper/pipeline/steps/ball_select.py`.

**F1: lock-in through the shared miss state and the 60 m cap.**
- `rerank` keeps one miss state per frame. Its exit point (`missw`) is the exit of whichever
  path entered the miss most cheaply; the code calls this "a greedy approximation".
- A path can only reach a candidate with no physical predecessor through the miss state.
- From the miss state, re-acquisition beyond `min(2.5·(dur+gap) + 8, 60)` m of that exit point
  is forbidden, unless it is an out-of-bounds or aerial re-entry (`reacq_cap_max_m = 60`). On
  top of that, 0.07 cost per metre beyond 6 m.
- So while the best path sits on a distractor, the true ball's hypothesis dies at every
  detector gap. It cannot be re-born more than 60 m from the distractor.

The synthetic check (inline, nothing committed): the shipped config, a static distractor at
world (5, 30) m with p = .30, and a ball about 80 m away, detected with p = .60 and drifting
0.2 m per step. The ball is absent for the first 20 steps.

| setting | timeline (d = distractor, . = miss, B = ball) |
|---|---|
| shipped | d×20, then **miss for 105 steps** (the ball is detected throughout), then B only from step 125, the step the ball came within 60 m |
| `reacq_cap_max_m = 0` | d×19, then B from step 20 |
| ball 40 m away, shipped | d×20, then B from step 22 |

On a real track the miss run is upsampled as a blank gap, so the planner holds its bearing.
Whether the path sits on the distractor or in the miss state depends on the cost balance;
either way the ball is unreachable. The shipped behaviour matches the Spencerport signature:
a distractor median 87 m away (p25 68.9 m, so at least three quarters lie beyond 60 m),
static for seconds, almost no impossible jumps, and no re-acquisition over 60 m
(EXP-GATE-SPC-CHECK). **This is a hypothesis about the real misses until B-E0 counts it on
dev games.**

**F2: static persistence is a whole-game share.**
- `static_persistence` divides each 2 m cell's occupancy by the number of frames in the whole
  dump, which for ball_select is the whole game.
- A tent present all game scores about 1.
- An object that sits still for 20 s (a spare ball, a cone, a bag, a resting player's head)
  scores about 0.01 and is not penalised.
- The selector's `persistence` feature is computed the same way.
- The "seconds-long" distractors in the facts are exactly the case this misses.

**Other code facts the design depends on:**
- `offfield_gate` is off in the shipped chain (EXP-BALL-38 shipped field-only).
- The Kalman RTS smoother runs on ground-plane metres. An aerial ball's ground projection
  becomes a huge, false ground velocity there.
- The planner is a causal EMA (pan gain 0.04-0.12 per frame of the error), although the whole
  track is known offline. By construction it can move 0.12 × the error in one frame, which is
  more than 100 °/s after a re-acquisition swing of one view width. It has no rate or
  acceleration limit.
- The render clamps the view *centre* yaw to the field extent ± 8°, and at most to ±90° (the
  panorama edge). With a view about 41-52° wide, a centre near ±90° puts up to half the view
  outside the panorama. `render_top_cap_deg = 8` deliberately allows a black top cap. Both
  produce black (O3). The black edge was chosen on 2026-07-10 (STATUS: "the camera stops at
  the source edge [...] shows the honest black source edge"). O3 reverses that choice; record
  the reversal in DECISIONS if it is adopted.

---

## 2. Literature: standard practice and what this design adopts

The table lists what each work does and reports. Numbers were read from the papers where marked
†. The rest are from abstracts or indexes.

| work | what it does | reports | adopted here |
|---|---|---|---|
| Yu, Leong, Xu, Tian 2006, IEEE TMM 8(6) | Broadcast soccer. Ball candidates from size estimates; **trajectories, not single frames**, verified with a Kalman filter | the trajectory-based approach | Decide identity on trajectories, per hypothesis |
| Ren, Orwell, Jones, Xu 2009, CVIU 113(5); Ren et al. BMVC 2004, TCSVT 2008 | Multi-camera soccer. Kalman tracks scored on ground speed, longevity, size and colour. Ball **phases rolling / flying / in possession / out of play**, each with its own trajectory model | phase models feed low-level tracking | The mode set (§3.3) |
| Maksai, Wang, Fua, CVPR 2016 † | Ball and players tracked jointly as a mixed-integer program. Per-state physics: flying uses gravity `(1,0,0,−g/fps²)` on z; rolling is constant velocity ("we neglect the effect of friction"); a max speed per state. In possession there is no physics, but a player must be nearby | outperforms the other approaches on all 6 datasets, including Soccer-ISSIA | Per-mode physics; possession tied to players; global (offline) optimisation |
| Vorobev, Prosvetov, Elhadji Daou 2025, arXiv 2506.07981 † | **One broadcast camera.** Modes J (gravity flight with bounces), P (possession), W (wait after a kick), O (out of pitch, waiting for a throw-in or corner). Depth: each detection's ray is discretised in 3 cm steps. Beam of the K ≈ 1000 most probable hypotheses; latency buffer L | Table 2, L = 50: Accuracy@0.5/1/2/4/8 m = .59/.66/.67/.71/.71; kick F1 .74, out-of-pitch F1 .79; 53 fps on one CPU core. The offline MIP (Maksai) scores .56/.64/.68/.73/.77 at 6 fps | **The core of §3.4:** a multi-mode beam filter with per-hypothesis state and ray-based 3-D flight. Offline we can afford a long look-ahead plus a backward pass |
| Ribnick et al. 2009 (as cited by Vorobev, Table 2) | An EKF that recovers a projectile's depth and velocity from one camera | Accuracy@8 m .69 | Monocular 3-D flight is solvable under gravity |
| Parisot, De Vleeschouwer 2016, J. Real-Time Image Proc. | RANSAC fits of **ballistic arcs** to noisy candidates, compared with graph methods | consensus is competitive with graph methods and extends to one view | Arc fitting to propose air-mode hypotheses (§3.4) |
| Reid 1979 (MHT); Blom, Bar-Shalom 1988 (IMM); Zhang, Li, Nevatia CVPR 2008; Berclaz et al. TPAMI 2011 | Multi-hypothesis tracking; interacting multiple models for mode switching; min-cost flow and k-shortest paths with **skip edges for occlusion** | standard tracking theory | Per-hypothesis coasting, mode mixing, skip edges instead of a shared miss state |
| Huang et al. 2019 (TrackNet), arXiv 1907.03698 | A heatmap detector over consecutive frames for tiny, fast balls | — | The detector stays as decided; multi-frame input is a detector option, outside this design |
| Kim, Grundmann, Shamir, Matthews, Hodgins, Essa, CVPR 2010 | **Player motion fields predict where play goes**: a dense field from the players' ground motion and its convergence points | tested on soccer plays | Player context as a prior and a framing fallback (§3.6) |
| Amirli, Alemdar 2022 (APJESS) | Predicts the ball's 2-D position from player positions alone (300 pro matches, optical tracking) | MAE 7.56 m (x), 5.01 m (y) | Players locate the ball to within metres, not exactly: a prior, never a replacement |
| Carr, Mistry, Matthews, ACM MM 2013 | A robotic camera follows a rough player ROI; a virtual camera resamples **after a short delay** for smoothness | more like human operators than robotic control alone; longer delays plan better | Offline means unlimited delay: plan the whole path with look-ahead |
| Chen, Le, Carr, Yue, Little, CVPR 2016 | Learns pan angle from player positions, with smoothness built into the predictor | beats baselines; learned on human operators | Background only; we have no operator data for our games |
| Chen, De Vleeschouwer 2010, CVIU 114 | Autonomous basketball production; viewpoints **smoothed against flicker and discontinuous story-telling** | fewer artifacts | Continuity is a hard requirement, not a filter afterwards |
| Grundmann, Kwatra, Essa, CVPR 2011 † | The camera path as an LP: minimise w1·|D(P)|₁ + w2·|D²(P)|₁ + w3·|D³(P)|₁. "Inclusion constraint: a crop window [...] should always be contained within the frame rectangle"; saliency constraints; "the most pleasant viewing experience is conveyed by [...] static cameras, panning ones [...]" | paths made only of static, constant-velocity and constant-acceleration segments; example weights w1 = 10, w2 = 1, w3 = 100 | **The core of §3.7:** an L1 path optimisation with a hard inclusion constraint (no black) and a saliency (ball) constraint |
| Gandhi, Ronfard, Gleicher, CVMP 2014; Kumar et al. 2017 | Virtual PTZ sub-clips from **one static wide shot**, by L1 convex optimisation with cinematographic rules | sub-clips usable for editing | The same setting as ours (one fixed wide master shot) |
| RED "Panning speed" (industry guidance) † | "pan no faster than a full image width every seven seconds", based on 24 fps viewing | a rule of thumb | Our output is about 20 fps, so judder matters; limits in §3.8 |
| Goff, Asai, Hong (Proc. IMechE P) † | Wind-tunnel drag of match balls. F_D = ½ρA·C_D·v², A = 0.038 m², ρ = 1.2; κ = ρA/2m = 0.0527 m⁻¹ | C_D = 0.16 (Brazuca) and 0.20 (Jabulani) at 35 m/s; "super-critical at 20 m/s" | Drag in the air mode |
| Rađa et al. 2019, PLOS ONE † | Youth instep kick speed (U-15/17/19, male academy) | U-15 first team 100.27 ± 4.76 km/h (27.9 m/s); reserves 90.59; U-19 first team 111.3 ± 4.35 km/h (30.9 m/s) | Kick cap 36 m/s (§3.1) |
| ISSS ball-roll methods note (Gabrielsen) † | Surface roll tests. FIFA EN 12234 needs 6.0-10.6 m of roll from a 1 m drop (about 3.2 m/s at impact); deceleration modelled as `dec = a + b·v` | method and requirement | A rolling deceleration of about 0.5-1 m/s² (my derivation from v²/2d, to be measured, §3.1) |

**The standard answer, in one line.** Track the ball as a multi-mode physical system with
per-hypothesis state, using players as context. Choose identity over whole trajectories, not
frame by frame. Then plan the virtual camera as a constrained L1 path optimisation over the
whole offline sequence. Inclusion (no black) and the subject (the ball) are constraints;
smoothness is the objective.

---

## 3. The design, stage by stage

### 3.1 Geometry, units and physical constants
- **Pixels to rays.** The render already maps a panorama pixel to (yaw, pitch)
  (`pixel_to_yaw_pitch`, linear in both on a 180° panorama). Every detection becomes a ray.
- **Camera pose from the polygon.** The near and far touchlines give two depression angles at
  each yaw. With field width W, `tan θ_near = h/d₀` and `tan θ_far = h/(d₀ + W)` give the
  camera height h and setback d₀. W is the assumed scale anchor, 60 m by default
  (`DEFAULT_FIELD_WIDTH_M`). It is uncertain on youth fields, and DECISIONS 2026-07-24 (m),
  (n) and (p) already found the scale assumption structurally wrong on one game. So h and d₀
  carry W's uncertainty, and any physics threshold derived from them must be checked on a
  dev game. This is Mark's 2026-07-24 (p) "ray geometry, polygon as a scale anchor only",
  applied to tracking.
- **Ground points.** A ground ray meets the field plane at one point. Use the ray model on
  the ground too, not the 10-point homography. Design A measured, under the renderer's
  projection, that the outline's straight edges miss the true lines by up to 42 px (Fairport
  05.30) and 92 px (BU15 06.07); I have not re-measured this. An **aerial** ray does not meet
  the plane under the ball: its ground intersection
  lies beyond the ball. That is why aerial balls read as fast, far or off-field in metres
  (EXP-BALL-30). Most off-outline *labelled* balls are not aerial, though: they are out of
  bounds (§1.2 update), which mode O handles. A ball off the outline is therefore never a
  reason on its own to drop it.
- **Constants.** Each is used as a bound plus a noise allowance, never as a point estimate:

| constant | value | source |
|---|---|---|
| frame rate | 19.47 fps (production, STATUS); per game from the stream | STATUS |
| max kick speed | **36 m/s = 1.85 m per source frame** (the code allows 2.5 m/f = 48.7 m/s, and the hard gate is at 3× the allowance) | Rađa 2019: the U-19 first team *averages* 30.9 m/s, and a cap must bound the fastest kick, not the mean. The draft's 30 m/s would forbid real kicks from older teams. A slightly high cap costs little, because depth noise dominates the gate. Raised on reconciliation with design A |
| gravity | 9.81 m/s² = 0.0259 m per source frame² | — |
| air drag | a_drag = κ·C_D·v², κ = 0.0527 m⁻¹, C_D about 0.2 (supercritical); 6.6 m/s² at 25 m/s | Goff, Asai, Hong |
| rolling deceleration | about 0.5-1 m/s² (derived: v²/(2·roll) with 3 m/s and 5-10 m of roll), speed-dependent; plus air drag when fast | ISSS note; **measure on dev labels** |
| ball diameter | 0.22 m (size 5) / 0.20 m (size 4) | code |

- **Metres to pixels.** With J(x) the local metres-per-pixel Jacobian (already computed in
  `rerank` as `fsig / phys_sigma_px`), one step of length v_max·Δt allows a pixel distance of
  v_max·Δt / J(x).
  - Example: on the Dahua rig, EXP-BALL-32 measured J ≈ 0.02 m/px near and 0.13 m/px at the
    far line. 36 m/s is then about 92 px per frame near and 14 px per frame far.
  - Reolink 7680 px panoramas differ. Compute J per game; never hard-code pixels.
  - Measurement noise stays a separate, depth-dependent term (σ_px·J), as now. Speed and
    noise are not merged into one loose cap.
- **Field geometry bounds motion.** Ground travel is bounded by speed, and with a 95 × 60 m
  field no ground ball crosses the field in under about 3 s. Every gap-crossing hypothesis
  carries its own reachable set.

### 3.2 Detection (no detector change in this design)
The detector and its gate are decided elsewhere. Three detection-side rules follow from
tracking:
- **Track-guided re-detection (Mark's backfill, EXP-DEV-5).** The pipeline is offline. When a
  live hypothesis predicts the ball inside a region with no candidate, re-run the detector on
  that region, at a lower score floor, over the frames of the gap. The ring buffer EXP-DEV-5
  recommended makes this cheap. It targets the 28/115 detection misses without a new model.
- **Tracked tiles must not cause lock-in.** EXP-BALL-75's tracked tiles look near the
  *previous* pick. If the pick is a distractor (F1), tiles look near the distractor, the ball
  goes undetected and recovery is impossible. That is why tracked windows "can cost
  ball_select up to 15 in-frame points".
  - Rule: a full sweep runs at least every 2 s.
  - A sweep also runs around the player cluster's centroid (§3.6) and around every live
    hypothesis in the beam, not only the best one.
- **Size is not used for association yet.** Size continuity collapsed with measured sizes
  (EXP-BALL-56). Blob size enters only as a soft check on the *air* mode's predicted apparent
  diameter (from the 3-D range), and only once a detector's sizes are validated.

### 3.3 Ball state model (modes and physics)
Each hypothesis has a mode and a state. Following Ren et al., Maksai et al. and Vorobev
et al., adapted to the panorama:

| mode | state | motion model | exit conditions |
|---|---|---|---|
| **G: ground** | (X, Y, vx, vy) on the field plane | constant velocity minus rolling deceleration (bounded, §3.1); process noise lets a touch change velocity only near a player | a kick (speed jump near a player) → A or G; leaving the polygon → O |
| **A: air** | (X, Y, Z, vx, vy, vz) | ballistic: gravity plus drag; one bounce with restitution e (a bound in [0.4, 0.8], to be measured) back to A or G | landing → G; above the panorama top → U; out of play → O |
| **U: above view** | the A state at exit, plus the exit time | ballistic coast with no detections expected. The time out of view bounds vz, and the landing is the exit point plus v_xy·T. Coasting here is correct, not a miss | re-entry near the predicted spot and time |
| **H: held or contested** | a position tied to a person box (foot point) | no ball physics (Maksai: "we require the presence of someone nearby"); speed bounded by player speed (~8 m/s) | release → W/G/A |
| **O: out of play** | the crossing point and its line type | rules (§3.5): touchline → throw-in at the crossing; goal line → goal kick or corner; goal → centre spot. The game ball stays a hypothesis while out: it is continuous from the exit point and stays inside a bounded out-of-play region beyond the line (the exit, the fetch area and the restart spots). The camera keeps it in frame but holds wider and steadier | restart: the ball static at a restart spot, then a kick |
| **D: dead ball in play** | a fixed position | static, for free kicks, kickoffs and keeper holds; players gather (§3.6) | a kick |

- **Why modes matter for O1.** A *wrong* mode makes the tracker wrong and confident: the
  ground model reads an aerial ball as a 20 m jump. The fix is not to loosen the gates; it
  is to give the jump a mode where it is physical.
- **Air-mode depth from one camera.** As Vorobev: each air hypothesis carries a position on
  the detection's ray, and the beam keeps several depths. Gravity resolves the depth within a
  few frames, because the vertical image motion over time fits only one range. Seeds come
  from RANSAC parabola fits on 5-9 consecutive candidates (Parisot) and from kick events
  (§3.6).
- **Mode priors for transitions:**
  - G→A only near a player, or as a bounce;
  - H requires a person box within 2 m;
  - O is entered only across a line;
  - D needs low speed for at least 1 s.
  These priors make a static far distractor unlikely as the ball: it is static (D) but has no
  players around it and no kick leading to it, and when it is off-field it is not O, because
  no line crossing led there.

### 3.4 Association: a per-hypothesis beam filter with a backward pass
- **Structure.** A forward beam of the K most probable hypotheses, K = 200-1,000 (Vorobev
  runs K ≈ 1000 at 53 fps on one core). Each hypothesis carries (mode, state, covariance,
  last-detection time, log-weight). Every frame, each hypothesis branches:
  - take each candidate inside its own physically reachable gate (speed bound plus noise);
  - or coast (no detection), with a coast cost that depends on the mode:
    - cheap in U and O;
    - moderate in A (small, fast ball);
    - expensive in G only when it is in the open, away from players.
  New hypotheses are born from:
  - candidates with no parent;
  - arc fits;
  - rule spots (§3.5).
  The beam is pruned by weight, keeping diversity: at most m hypotheses per 5 m cell.
- **What replaces F1's shared miss state.** Coasting belongs to each hypothesis. The true ball's
  hypothesis survives a gap with its *own* last state and its own reachable set, while the
  distractor's hypothesis keeps its own. **No cap is ever measured from another hypothesis's
  position.** That is the whole fix for F1, and it is standard multi-hypothesis practice
  (Reid; Vorobev; skip edges in network flow).
- **Offline advantage.** Run forward, then backward (a fixed-lag or full smoother, RTS-style),
  so a frame's decision uses the future as well as the past. A gap-bridging hypothesis that the
  future supports wins, even when it looked worse at the gap. The output is a **posterior per
  frame**: a weighted mixture of the beam's positions, not one point. The planner uses it
  (§3.7), and the single best path is also written, for `trajectory.json` compatibility.
- **Emission (per candidate, per hypothesis):**
  - the learned selector's P (unchanged; human labels only);
  - a **local dwell** penalty, replacing F2: the share of frames in ±10 s where a candidate
    occupies the same 2 m cell. The game ball dwells only in mode D, and D requires players
    near it.
  - an off-field term that is mode-aware, never a hard outline filter:
    - free in O when the candidate continues a path that physically reached the line from
      play, or re-enters near a restart spot;
    - free in A (a projected aerial ball);
    - penalised only for a *fresh* off-field candidate with no continuous path from the
      in-play ball. That is the crowd, a spare ball or a warm-up ball behind a line
      (EXP-BALL-38's lesson, now gated by state rather than by a margin);
  - player context (§3.6).
- **Continuity.** Every frame's estimate is a function of the previous frame's hypotheses plus
  physics. That is Mark's "each new frame is preceded by the ball location of the previous
  frame", made literal.

### 3.5 Soccer rules (out of play and restarts)
- Already in code: a touchline exit gives a throw-in at the crossing; an end-line exit gives a
  goal kick about 6 m infield, either corner, or the crossing. Measured re-entry is 7.4-11.5 m
  from the crossing, after 7-20 s (EXP-BALL-35).
- **Added:**
  - **Goal.** An end-line crossing between the posts, the ball in the net, then players
    walking to their halves: the restart is the **centre spot**. Kickoff anchors from the game
    phases are already supported (`rerank(anchors=...)`) and are used for every half start
    and every goal.
  - **Ball fetched or carried back** in O (corrected 2026-12-06 after Mark's reading of the
    off-outline balls). The game ball is still followed while out of play, because Mark
    labels it "ball" and it is scored. Its hypothesis is confined to the out-of-play region:
    the exit point, the area beyond the line where it is fetched, and the restart spots. The
    camera frames that region wider and steadier (§3.7) rather than chasing every step of
    the carry. A spare or warm-up ball has no continuous path from the in-play ball, which
    is what separates it from the game ball.
  - **Free kicks.** D mode. A static ball with players gathering at 9 m is the restart point.
    The ball's position before the whistle is the prior, within about 10 m.
  - **Truth labels** marked "out of play" are not scored. The framing must still be sensible
    there, and continuous into the restart (O2).

### 3.6 Player context
- **Source.** The shipped COCO person model (`phase_detect`), at 1-2 Hz on 1/3-scale tiles,
  as EXP-BALL-80 step 3 specifies. A box counts when its foot point is inside the polygon or
  within 60 px of it. Cost rule: ≤ 0.25 h per game on the Iris Xe, or it does not ship.
- **Uses, all as priors, never as the ball:**
  1. The **action region**: a kernel density of foot points. The existing
     `action_density_prior` (EXP-31: +5 points R15 at weight 0.5) is in code and unused.
     Amirli and Alemdar put the ball within metres of what the players predict, but not
     exactly, so this is a prior.
  2. **Mode evidence.** H needs a box nearby, a kick needs a box at the launch point, and D
     needs players gathering.
  3. **Distractor evidence.** A static candidate more than 25 m from every player, for longer
     than 3 s, is not the ball in G or D.
  4. **Framing fallback.** When the posterior is diffuse (a long detection gap), frame where
     the players' motion converges (Kim et al. 2010) rather than holding an empty spot.
- **Provenance.** Person boxes are inputs only, never targets (EXP-BALL-80's clause).

### 3.7 Framing controller (offline, constrained, uncertainty-aware)
- **Decision variables, per frame:** yaw ψ_t, pitch φ_t, horizontal field of view f_t, in
  degrees.
- **Hard constraints:**
  1. **Inclusion (O3).** The view samples only valid panorama pixels. It is computed from the
     render's own maps as a precomputed feasibility table F(ψ, φ, f) on a 0.5° grid; the
     leveling warp and corners are included. For the cylindrical crop this is about
     |ψ| ≤ 90° − f/2, and the vertical limits follow from φ and the 16:9 aspect.
     `render_top_cap_deg` becomes 0. The renderer's clamp then never binds (it stays as a
     safety net, logged if it fires).
  2. **Rates (O2):** |Δψ|, |Δφ| and |Δf| per frame, and their second differences, within
     §3.8's limits.
  3. **Containment.**
     - The ball's **credible region** C_t (the smallest set holding 90% of the tracker's
       posterior) lies inside the view minus a 5% margin, when such a view exists within
       f ≤ f_max.
     - Otherwise, the view contains the most probable mode and as much posterior mass as fits.
     - Containment is made soft with a large L1 penalty, so the problem is always feasible.
- **Objective.** As Grundmann et al., minimise w1·|Dx|₁ + w2·|D²x|₁ + w3·|D³x|₁ over x = (ψ, φ, f).
  The weights are fixed by the declared limits, not tuned on any gate game. Added to that:
  - a composition term: the posterior mean near the target point, with lead room along the
    velocity;
  - a zoom term pulling f toward the calibrated broadcast width for the depth (the current
    zoom curve is kept as the target);
  - L1 makes static and constant-pan segments, which is what broadcast operators do
    (Grundmann; Gandhi).
- **Solver.** A banded LP/QP over the active play, in overlapping 60 s windows with 10 s
  overlap, keeping the first 50 s. Alternatively, a Viterbi over a discretised (ψ, f) lattice
  with rate-limited transitions: numpy only, globally optimal per window, and the same
  dynamic-programming machinery as the tracker. The choice is an implementation decision.
- **Behaviours this produces, without special cases:**
  - **Uncertainty-aware zoom.** A diffuse posterior widens f; a sharp one tightens it. This is
    EXP-BALL-80 amendment 3's "framing that knows when it is unsure", driven by the posterior
    instead of top-k.
  - **Stoppage hold (Mark).** In O and D modes the posterior is a fixed spot or restart set,
    so the optimal path is static.
  - **Kick look-ahead.** The offline path starts panning before a long ball, because the
    future posterior is known. It is not a reaction afterwards.
  - **Edges.** When the ball is near the panorama's lateral edge, the view stops at the edge
    and the ball moves off centre. It stays in frame, because the view's own edge reaches
    the panorama's edge.
- **The planner owns all camera intelligence** (Mark's dumb-renderer decision, 2026-07-09/10).
  The renderer's vertical framing solve (`_solve_framing`) moves into the planner, so the
  planned view *is* the rendered view, and O1 and O2 are scored on the same path.

### 3.8 Smoothness co-metric: limits declared now
All are measured on the final rendered view (ψ, φ, f) per output frame, over active play, in
degrees and seconds:

| id | measure | limit (pass) | basis |
|---|---|---|---|
| S1 | pan speed \|ψ̇\| | max ≤ 30 °/s; p95 ≤ 12 °/s | 25 m/s ground ball crossing at about 50 m range ≈ 29 °/s; faster balls cross the frame (broadcast "let it run") |
| S2 | pan acceleration \|ψ̈\| | max ≤ 45 °/s² | reaches 30 °/s from rest in 0.67 s; no whip |
| S3 | tilt \|φ̇\| / \|φ̈\| | ≤ 10 °/s / ≤ 20 °/s² | vertical motion reads as nausea before horizontal does |
| S4 | zoom \|ḟ\| | ≤ 6 °/s, and ≤ 15% of f per second | a slow ease (the current planner's ethos) |
| S5 | pan reversals | ≤ 2 per minute (sign change with ≥ 2° of travel on both sides within 3 s) | hunting is the most visible amateur artifact |
| S6 | high-frequency jitter | RMS of ψ − (1 s centred moving average of ψ) ≤ 0.3° | about 13 px at 1920 px output and a 45° view |
| S7 | black | 0 frames with any invalid sample | O3, hard (superseded: see the note below the table) |

S1-S4 and S7 hold by construction in §3.7, and are re-measured. S5 and S6 are outcomes. The
current product is measured on the same scale in B-E0. **These limits are fixed before any
result and are not relaxed afterwards.** If Mark's side-by-side review rejects a passing path,
the limits are amended by a dated decision, never fitted.

**Mark's answer (2026-12-06, relayed through design A after this draft; recorded in design A,
§4.9 and §10).** On design A's S table, Mark said "Use the proposed numbers". On black, he
chose "Allow a little black" over none, with 5% of the frame as design A's proposed size of
"a little". So design A's limits govern, and the limits above are reported beside them, not
enforced. O3 and S7 become "at most design A's declared black cap" in place of zero.

---

## 4. Mark's standing suggestions: where each one fits

Collected from STATUS, DECISIONS, EXPERIMENTS, GAMES and ROADMAP on
`experiment/clean-ball-labels`, with the key quotes spot-checked against the files.

| # | suggestion (source) | verdict in this design | reason |
|---|---|---|---|
| 1 | "the ball can't teleport, it follows physics", max speed, gravity, field geometry (2026-12-06; EXP-BALL-32 "base it on physics — velocity + gravity predict where the ball comes down") | **Core** (§3.1, §3.3) | Physics becomes per mode and per hypothesis. The 36 m/s cap replaces 2.5 m/f. Gravity and drag in A and U |
| 2 | "probably close to the cluster of players"; "use them as a cluster around the ball" (EXP-BALL-80) | **Adopted as a prior** (§3.6) | Literature: player-only prediction errs by metres (Amirli). Clearances leave the cluster (EXP-31 note). A prior, gated on cost |
| 3 | "each new frame is preceded by the ball location (and framing) of the previous frame" | **Core** (§3.4, §3.7) | Recursive per-hypothesis state; framing optimised with derivative limits |
| 4 | Rules of soccer when the ball goes out (EXP-BALL-35: "MUST return [...] near where it left") | **Kept and extended** (§3.5) | Adds goal → centre, D-mode free kicks, carry-back not followed |
| 5 | Hold the camera where play stopped (DECISIONS 2026-07-23 (h)) | **Adopted** as the planner's O/D-mode behaviour (§3.7) | Falls out of the optimiser. Today it was planned but never built |
| 6 | "Train the selector to return the frame that contains the ball [...] previous frame's location as input" (EXP-BALL-80) | **Adopted in the planner, not the selector** | Exposure bias and provenance stay out of the selector. The posterior-containment planner *is* "return the frame"; novel §5.1 makes it exact |
| 7 | Uncertainty widening (EXP-BALL-80 amendment 3, the Orchestrator from Mark's principle) | **Generalised** (§3.7) | Posterior credible region, not top-k; S4 caps the zoom rate |
| 8 | Re-acquisition near the loss point (EXP-BALL-39) and a hard teleport cap (2026-07-11) | **Kept in spirit, moved per hypothesis; the global cap is removed** | The physics is right for the ball. Applied to the *track*, it causes lock-in (F1) |
| 9 | Off-field: the blanket margin is wrong; a state-gated off-field search (EXP-BALL-38) | **Adopted via modes** (O, A) | Mark's diagnosis stands; modes give the state gate he asked for |
| 10 | Aerial: "we lose the ball once it leaves the ground"; detect it in flight or its **shadow** (EXP-BALL-40) | **Air and above-view modes** (§3.3). Shadow: novel §5.3 | The offline look-ahead interpolation failed (no trustworthy landing). Ballistic depth on rays replaces it |
| 11 | Location-aware persistence: sideline and technical area penalised, goalmouth gentle (EXP-BALL-47) | **Adopted, as local dwell plus players plus off-field** (§3.4) | F2 shows why the whole-game version misses short dwells |
| 12 | Size continuity (2026-07-13) | **Deferred** | Catastrophic with measured sizes (EXP-BALL-56). Returns only as the A-mode size check, with validated sizes |
| 13 | Size/expected ground ratio is aerial-unsafe (2026-07-13) | **Built in** | The 3-D A mode gives the expected diameter from range, not from the ground projection |
| 14 | Ray geometry for expected size; the polygon as a scale anchor (DECISIONS 2026-07-24 (p)) | **Adopted for the camera pose** (§3.1) | The same geometry gives h and d₀ for 3-D flight |
| 15 | Field depth as a selector feature (EXP-BALL-65) | **Rejected (stays reverted)** | Suppressed near balls; position belongs in the tracker's physics, not the emission |
| 16 | Tracked tiles; backfill "go back a few frames" (EXP-BALL-75, EXP-DEV-5) | **Backfill adopted** as track-guided re-detection. **Tracked tiles allowed only with sweeps** (§3.2) | Tracked tiles amplify F1 lock-in unless the whole beam and the player cluster are swept |
| 17 | One homegrown path; the dumb renderer (2026-07-09/10) | **Kept, and tightened** | Vertical framing moves into the planner, so the scored view is the rendered view |
| 18 | The rendered frame is the objective (2026-12-05 (d)); the viewport over detector metrics (2026-07-24 (k)) | **The governing rule** | Every experiment in §7 scores O1 through the render maps |
| 19 | Human labels only; no model trained on another model's outputs | **Respected** | Only the selector is learned, on human labels. Every new term is physics, rules or geometry; person boxes are inputs |
| 20 | Clicks are scarce; confirm-not-draw; time-uniform truth (2026-07-23 (e), 2026-12-04) | **Respected** | Dev truth is about 1,000 time-uniform clicks in total, including the 400 already planned (§6) |
| 21 | Events, not frames: "flips are NOT independent trials" (EXP-BALL-68) | **Respected** | Time-uniform labels about 24 s apart; an independence check is declared (§6.3) |
| 22 | Kickoff signature, whistle anchors (EXP-PHASE-05/15) | **Used** as identity anchors at kickoffs and after goals | Already supported by `rerank(anchors=...)` |
| 23 | The stabilise-first option for wind sway (EXP-BALL-57) | **Neutral** | No effect at moderate wind (EXP-BALL-63). Stays opt-in |
| 24 | Irondequoit is a hard golden-hour game (2026-07-24 (i)) | **Respected** | Excluded everywhere here. Dev also avoids its 06.04 sibling (§6.1) |

---

## 5. Novel ideas (separate from the standard design)

These are tried only after the standard stages, each with its own pre-declared step.

1. **The Bayes-optimal camera.** Choose the view path that minimises the *expected* miss
   probability under the tracker's posterior, plus the smoothness cost: a Viterbi over
   (ψ, f) whose emission is 1 − P(ball inside view). This is the exact form of Mark's "return
   the frame that contains the ball" and of O1 itself. The literature frames a point estimate;
   I found no published camera planner that optimises in-frame probability under a tracking
   posterior. Cheap: it shares §3.7's lattice.
2. **The time out of view gives the height.** When a ball leaves the panorama top, the time
   until it re-enters fixes its apex height under gravity (t_out ≈ 2·√(2Δh/g)). Together with
   the exit ray this pins the 3-D arc after the fact, which offline is enough. It turns the
   commonest loss (EXP-BALL-30) into a measurement.
3. **Shadow fusion (Mark's observation, EXP-BALL-40).** On sunny games, find the ball's ground
   shadow near the A-mode hypothesis's predicted shadow point (sun direction from the time and
   the field's orientation, or from players' shadows). The shadow's ground position plus the
   ball's ray triangulate height directly. Needs no new labels to check: the residual of
   predicted versus found shadows on dev games.
4. **Audio kick and whistle events.** The phase detector already finds whistles. A sharp kick
   transient gives the launch time for G→A switches. A whistle marks O/D entry, so the camera
   holds before the ball visibly stops.
5. **The player convergence point as the fallback target.** Kim et al.'s motion-field
   convergence, computed from our 1-2 Hz person boxes, is used *only* when the posterior is
   diffuse for more than 2 s. A wrong guess costs little then, because the view is wide.
6. **Hypothesis-aware detection sweeps.** Detector compute goes where the beam's posterior is
   (§3.2), rather than near the best path only. This turns EXP-BALL-75's speed work from a
   lock-in risk into a recall gain.

---

## 6. Dev benchmark (no gate game, no Irondequoit 06.15)

### 6.1 Games
- **Venue check (2026-12-06, after design A flagged it).** I decoded one frame per game on
  the server (streamed, nothing written there) and compared them by eye.
  - BU15 06.07, Lakefront SC home 06.07 and Pittsford 06.01 are on the **same field as the
    Chili Vortex 07.06 gate game**: the same tree line, the same white houses beyond the right
    goal, the same goal positions.
  - Fairport 05.30, Fairport 05.28 (a park with a green-roofed pavilion), Cleveland 05.09 (a
    turf stadium with a track) and Lakefront SC Sullivan 06.06 (a complex with a long
    building and fences) are each a different venue. None matches Spencerport gold 2 05.31 or
    Niagara Falls 07.12 either, which I checked the same way.
  - Rule: no game at a gate venue enters a dev decision.
- **Primary:** `heat__2026.05.30_vs_Fairport_away`, scored with a selector trained without it
  (EXP-BALL-79 fold).
  - `heat__2026.06.07_vs_BU15_-_Flaitz_away` keeps its EXP-BALL-80 labels and its fold, but
    it shares the Chili gate venue. **Its rows are reported separately and never enter an
    adopt decision.**
  - **Corrected 2026-12-06** (server, read-only): B's dense fit-game dumps do **not** exist
    yet. They are queue item 008c's output. `G:\pipeline_work\test\gate\b_arm` holds only
    the hn4 (heatmap) chains for these two games, written 2026-12-05.
  - Until 008c lands, B-E0 and B-E1 run on those hn4 chains and on the July full-game dumps
    (below), and say so. The decision on B's detector waits for 008c.
- **Sample spacing limits what each dump can test** (checked 2026-12-06, the full-game
  `meta.json` and `b_arm.log`; design A raised it).
  - The full-game dumps are `hm_reolink_hn2`, stride 8, top 24, floor 0.1. The `b_arm` hn4
    chains also run at stride 8. That is one sample every 0.41 s; a 36 m/s ball moves about
    15 m between samples. The product and the gate run `ball_detect` at interval 4.
  - **Valid at stride 8:**
    - B-E0's miss classification and candidate ceiling;
    - B-E1's cap ablation as a *mechanism* test, because the cap is in metres and does not
      depend on stride;
    - the framing steps (B-E2), which take a trajectory as input.
  - **Not valid at stride 8:** per-frame motion gates, short tracks, arc fits and mode
    switching (B-E1b, B-E4).
  - Those need product-stride (4) candidates. Stride-4 hn4 dumps exist under
    `G:\pipeline_work\test\camfollow\fop\dumps` (design A found them; I read each `meta.json`,
    2026-12-06). Each names a clip copy (`F:\opclips\...`), so the game is matched on its
    frame ranges:
    - `fair0530_hn4s4`: Fairport 05.30 (ranges end on b_arm's active play, start 300 frames
      earlier). **Usable.**
    - `upper90_hn4s4`: Upper 90 05.10 (ranges equal its full-game dump's). **Usable.**
    - `lakefront_hn4s4`: Lakefront SC **home** 06.07 (ranges equal its full-game dump's), a
      Chili gate venue. **Not usable.**
    - `pitmust_hn4s4`: Pittsford 06.01 by name (ranges differ from its full-game dump), a
      gate venue in any case. **Not usable.** `chili_hn4s4` is not opened.
  - So B-E1b and B-E4 can start on two dev games, Fairport 05.30 and Upper 90 05.10, before
    any new GPU run. The other three dev games need dense runs after the gate.
  - **No step is adopted on stride-8 evidence alone.** The adopting run is at stride 4.
- **Secondary.** Three more non-gate games, chosen in B-E0 by four criteria:
  - Reolink 7680×2160, checked in `game_registry.json`;
  - human halves in `game.json`;
  - an existing dense candidate dump (`G:\ballresearch\selector\fullgame`, stride 8, July
    2026, the earlier heatmap detector);
  - not at a gate venue.
  Verified on the server 2026-12-06 (read-only): those dumps exist for 16 games, including
  both fit games.
  - **Chosen (dump present, venue checked):** `heat__2026.05.28_vs_Fairport_away`,
    `flash__2026.05.09_vs_Cleveland_Force_SC_White_home`,
    `heat__2026.06.06_vs_Lakefront_SC_Sullivan_away`.
  - **Fifth game:** `flash__2026.05.10_vs_Upper_90_FC_home` (Reolink, dump present).
    - Checked by eye: it is the same home turf stadium as Cleveland 05.09. It is not a gate
      venue, but it adds a game, not a venue.
    - The alternatives share a dev venue too. Western NY Flash 05.30 was recorded four hours
      before Fairport 05.30 on the same day (design A), and Fairport 06.06 is at the Sullivan
      complex.
    - Venue diversity is therefore four venues across five games, reported per game.
  - **Dropped for a shared gate venue:** `heat__2026.06.07_vs_Lakefront_SC_home` and
    `heat__2026.06.01_vs_Pittsford_Mustangs_away`.
  - The draft's `heat__2026.06.10_vs_Lakefront_SC_away` and
    `heat__2026.06.08_vs_Hilton_Heat_Flaitz_away` have no dump there and are dropped.
  - The Reolink and human-halves checks are still to be done in B-E0(d).
  Excluded on purpose: `heat__2026.06.04_vs_Irondequoit_away` (same opponent as the excluded
  06.15 game) and `heat__2026.05.27_vs_Chili_Vortex_away` (same opponent as a gate game;
  possibly the same venue).
  - Each secondary game is scored with a leave-one-game-out selector (`kill_test_selector`
    on human labels, CPU).
  - Their detections come from the earlier detector, so arms are compared *paired, within a
    detector*. Results are reported per detector, never pooled across detectors.

### 6.2 Truth
- Time-uniform, as for the gate: `render_gate truth-set --n 200 --seed 0` per game over human
  active play, labelled ball / not visible / out of play in the far-ball labeller (full frame,
  no hint).
- The two fit games' 400 labels are the ones EXP-BALL-80 step 2 already plans: one labelling
  pass, two uses. Only Fairport 05.30's 200 count toward a decision; BU15's are reported.
- 800 more on the four other dev games, at the documented rate of about 400 frames in
  25-30 min, is about 55 min of Mark's time.
- At Spencerport's 88% scored, about 880 frames are scored in the decision pool (5 games ×
  200).
- The existing hard-frame labels (284 on the fit games) are a **screen only**: they are not a
  share of time.

### 6.3 Power and minimum detectable difference
- **The test.** A paired comparison on the same truth frames: b = frames the arm has in frame
  and the base does not, c = the reverse. Δ = (b − c)/n, with an exact two-sided sign test
  (McNemar).
- **Minimum detectable Δ** at α = .05 and 80% power, by the discordant share ψ (Connor's
  normal approximation):

| scored frames n | ψ = .10 | ψ = .20 | ψ = .30 |
|---|---|---|---|
| 340 (the first two labelled dev games) | .048 | .068 | .083 |
| 680 | .034 | .048 | .059 |
| 880-1,000 (all five) | ≈ .03 | ≈ .04-.045 | ≈ .05 |

- **Effect sizes in play are larger.** Spencerport's selection misses are 49% of scored
  frames, and the fit games' are 25% (71/284 on the screen). Fixing a third of them is
  +0.08 to +0.16. So the first decisions run on the first two labelled dev games, and the
  five-game set
  measures the smaller later levers (zoom, players).
- **Independence.** Time-uniform labels average about 24 s apart (2 halves × 40 min × 60 s × 20
  fps / 200 = 480 frames). Declared check: the lag-1 correlation of the miss indicator between
  consecutive sampled labels. If it is above 0.2, the test switches to a block bootstrap over
  2-minute blocks.
- **Release-bar arithmetic.** About 528 scored gate frames; a pass needs at least 476
  in frame. The pass probability by true rate is .49 at 0.90, .78 at 0.91, .95 at 0.92 and
  .99 at 0.93. The design target on dev is therefore **≥ 0.93 pooled with S1-S7 met**
  before a gate attempt is requested. The dev-to-gate shift is unknown (Spencerport looks
  harder: .35 against the fit games' .64 with the current detector + v7, on different
  detectors), which is a reason to aim above 0.92, not at it.

---

## 7. Pre-declared experiment plan (one screen; smallest decisive first)

Rules for every step:
- Dev games only (§6.1). Paired against the current base on the same truth frames.
- **Adopt** when Δ ≥ +0.03 with sign-test p < .05 pooled, no dev game drops by more than
  0.05, and S1-S7 hold. A pure framing step adopts on **non-inferiority** instead: the lower
  95% bound of Δ ≥ −0.02, with the co-metrics improved.
- Nothing is fitted on truth labels; constants come from §3.1 or are measured on dev
  *training* labels.
- Every adoption goes to the NEXT model's chain, never to the running gate.

| step | what (cost) | decides |
|---|---|---|
| **B-E0** | CPU, read-only, about 1-2 h, existing dumps, no new labels. On dev chains (B folds plus secondary dumps): (a) classify each selection miss: **cap-blocked** (the true candidate is more than 60 m from the path's miss exit), short-dwell distractor (local dwell > 0.5 in ±10 s, whole-game < 0.05), off-field, or other; (b) the share of labels outside the polygon, split into out of bounds (beyond a line, reached continuously from play; Mark's reading of the gate game) and aerial (above the field's image region with no line crossing), by image band; (c) the current product's S1-S7 and black share; (d) secondary-game eligibility | Order of work. B-E1 is run first if cap-blocked ≥ 1/3 of selection misses; otherwise B-E1b. If the aerial part of (b) ≥ 10% of labels, B-E4 moves up |
| **B-E1** | **One flag, no code.** `reacq_cap_max_m = 0` (and a second arm with `reacq_dist_w = 0` too), replayed through ball_select + plan_camera + render maps on dev; screen on the 284 labels, decide on the dev truth labels (Fairport 05.30 first, then the others as they are labelled; BU15 reported, not decided on). Stride 8 = a mechanism test; adoption needs the stride-4 rerun | Tests F1 on real data. Adopting it alone is allowed under the rule above, but B-E1b is the real fix |
| **B-E1b** | The per-hypothesis beam filter (§3.4) with modes G/O/D (no A/U yet), local dwell, the 36 m/s cap. Code plus CPU, on stride-4 candidates only | The structural fix against the better of base and B-E1 |
| **B-E2** | The constrained planner (§3.7): inclusion, limits, posterior containment, stoppage hold; on B-E1b's output against the EMA planner | Non-inferiority on O1; S1-S7 must pass (as amended by Mark's answer in §3.8); black within the declared cap |
| **B-E3** | Player context (§3.6) as a prior plus a fallback. GPU person pass at 1-2 Hz on the dev games (≤ 0.25 h per game on Iris Xe, measured first) | Adopt rule. Runs only after its cost check passes |
| **B-E4** | Air and above-view modes with ray depth, arc seeding and the out-of-view apex (§3.3, novel 2) | Adopt rule; earlier if B-E0(b) is large |
| **B-E5** | Novel ideas 1, 3, 4, 6, one at a time | Adopt rule each |
| **Gate request** | Only when dev pooled ≥ 0.93 with S1-S7 met, then the gate's own procedure plus Mark's side-by-side | The release bar |

Order and timing: B-E0 and B-E1 are CPU only and can run as soon as the fit-game truth labels
exist (B-E1 screens on the existing 284 labels even earlier). No GPU before B-E3.

---

## 8. Risks and open questions
- **F1 may explain fewer real misses than the synthetic case suggests.** B-E0(a) measures it
  before any build. If cap-blocking is rare, B-E1b still fixes the shared-miss collapse,
  which also kills the ball's hypothesis at short gaps when a distractor path is momentarily
  cheaper.
- **Caution from design A (its measurement, not re-checked by me).** On the two fit games
  the wrong track sat a median 47-57 m from the ball, and it was moving at 0.6-0.8 m per
  frame, not static. So cap-blocking (more than 60 m) may explain less there than on
  Spencerport, and a moving distractor is not caught by local dwell. B-E0(a) decides between
  B-E1 and B-E1b on dev for this reason.
- **Removing the cap could bring back the far swings it was added for** (the 2024 Spencerport
  0:28 grab, EXP-BALL-39). B-E1 measures it on O1 and S5. The per-hypothesis gates in B-E1b
  are the principled answer.
- **Resolved (2026-12-06): the 80/176 outside-polygon clicks are out-of-bounds balls**
  (Mark; EXP-GATE-SPC-CHECK). So mode O, with its continuity rule and its in-frame framing,
  matters more than mode A. B-E0(b) now separates out-of-bounds labels from aerial ones on
  dev, so B-E4's priority rests on the aerial share only.
- **The field-width scale (60 m assumed)** biases h and d₀, and with them every metric
  threshold. The bounds are deliberately loose and carry a noise term. Measure on dev.
- **Rolling deceleration and bounce restitution are not measured** on our fields. They are
  bounds, not fits, until they are measured on dev training labels.
- **The S1-S7 numbers are physics-derived, not taste-derived.** Mark's side-by-side review is
  the final check. Any change is a dated decision.

## 9. References
- Yu, X., Leong, H.W., Xu, C., Tian, Q. (2006). Trajectory-based ball detection and tracking in broadcast soccer video. IEEE TMM 8(6):1164-1178. https://dblp.org/rec/journals/tmm/YuLXT06.html
- Ren, J., Orwell, J., Jones, G.A., Xu, M. (2009). Tracking the soccer ball using multiple fixed cameras. CVIU 113(5):633-642. https://strathprints.strath.ac.uk/id/eprint/29269 ; Real-time modeling of 3-D soccer ball trajectories from multiple fixed cameras (TCSVT 2008). https://strathprints.strath.ac.uk/id/eprint/29273
- Maksai, A., Wang, X., Fua, P. (2016). What Players Do with the Ball: A Physically Constrained Interaction Modeling. CVPR. https://arxiv.org/abs/1511.06181
- Vorobev, D., Prosvetov, A., Elhadji Daou, K. (2025). Real-time Localization of a Soccer Ball from a Single Camera. arXiv:2506.07981. https://arxiv.org/abs/2506.07981
- Parisot, P., De Vleeschouwer, C. (2016). Consensus-based trajectory estimation for ball detection in calibrated cameras systems. J. Real-Time Image Processing. https://link.springer.com/article/10.1007/s11554-016-0638-3
- Reid, D.B. (1979). An algorithm for tracking multiple targets. IEEE TAC 24(6). Blom, H., Bar-Shalom, Y. (1988). The interacting multiple model algorithm for systems with Markovian switching coefficients. IEEE TAC 33(8).
- Zhang, L., Li, Y., Nevatia, R. (2008). Global data association for multi-object tracking using network flows. CVPR. Berclaz, J., Fleuret, F., Türetken, E., Fua, P. (2011). Multiple object tracking using k-shortest paths optimization. TPAMI.
- Huang, Y.-C. et al. (2019). TrackNet. arXiv:1907.03698. https://arxiv.org/abs/1907.03698
- Kim, K., Grundmann, M., Shamir, A., Matthews, I., Hodgins, J., Essa, I. (2010). Motion Fields to Predict Play Evolution in Dynamic Sport Scenes. CVPR. https://la.disneyresearch.com/publication/motion-fields-to-predict-play-evolution-in-dynamic-sport-scenes/
- Amirli, A., Alemdar, H. (2022). Prediction of the ball location on the 2D plane in football using optical tracking data. APJESS. https://open.metu.edu.tr/handle/11511/102180
- Carr, P., Mistry, M., Matthews, I. (2013). Hybrid robotic/virtual pan-tilt-zoom cameras for autonomous event recording. ACM MM. https://la.disneyresearch.com/publication/hybrid-roboticvirtual-pan-tilt-zoom-cameras-for-autonomous-event-recording/
- Chen, J., Le, H.M., Carr, P., Yue, Y., Little, J.J. (2016). Learning Online Smooth Predictors for Realtime Camera Planning using Recurrent Decision Trees. CVPR. https://openaccess.thecvf.com/content_cvpr_2016/html/Chen_Learning_Online_Smooth_CVPR_2016_paper.html
- Chen, F., De Vleeschouwer, C. (2010). Personalized production of basketball videos from multi-sensored data under limited display resolution. CVIU 114. https://research.dial.uclouvain.be/handle/2078.5/253653
- Grundmann, M., Kwatra, V., Essa, I. (2011). Auto-Directed Video Stabilization with Robust L1 Optimal Camera Paths. CVPR. https://cpl.cc.gatech.edu/projects/videostabilization/
- Gandhi, V., Ronfard, R., Gleicher, M. (2014). Multi-Clip Video Editing from a Single Viewpoint. CVMP. https://hal.archives-ouvertes.fr/hal-01067093 ; Kumar, M. et al. (2017). Zooming On All Actors. Computer Graphics Forum.
- RED Digital Cinema. Panning speed (RED 101). https://www.reddigitalcinema.com/red-101/camera-panning-speed
- Goff, J.E., Asai, T., Hong, S. A comparison of Jabulani and Brazuca non-spin aerodynamics. Proc. IMechE Part P. https://tsukuba.repo.nii.ac.jp/record/32041/files/JSET_228-3.pdf
- Rađa, A. et al. (2019). Ball kicking speed as a youth performance indicator. PLOS ONE 14(5):e0217101. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0217101
- ISSS. Ball roll test methods (Gabrielsen). https://www.isss-sportsurfacescience.org/downloads/documents/A7ZD60AH55_Gabrielsen_Ball_Roll.pdf.pdf
- Connor, R.J. (1987). Sample size for testing differences in proportions for the paired-sample design. Biometrics 43(1):207-211.
