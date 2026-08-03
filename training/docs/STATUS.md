# Current Status

*Last updated: 2026-08-02 (night) — EXP-OP-36 CLOSED: NO-GO for promotion (hn4 stays champion) — far ceilings unchanged on spc AND windy fair; but hm_v4 uniform shows a DECISIVE fair far-argmax collapse (0.316 vs hn4 0.724) and --far-weight 2.0 RESCUES it (0.713) — EXP-BALL-14 does not generalize. F-OP borrow window OVER (gaming gates back). Four-lever arc complete: 34 no-go, 35 no-go, 36 no-go-with-yield, 37 dcB==A0 validated.*

## 2026-08-02 (night) — EXP-OP-36 CLOSED (results banked; full table in EXPERIMENTS)

- **Both arms trained clean** (F-OP, done 07-31 12:48): hm_v4 best@ep11 val 0.372;
  hm_v4fw best@ep22 val 0.397; ckpts `D:\opstage\runs\hm_v4{,fw}\best.pt` +
  `G:\ballresearch\reference-label\runs\hm_{v4,v4fw}\best.pt` (4.2 MB each, pulled to server).
- **Held-out reads (server 1060; EXP-BALL-70 audit, one scorer for arms + anchors):**
  far CEILING tied everywhere (spc 0.948/0.957 vs 0.965-0.974; fair 0.977 both vs 0.983 —
  all CIs overlap). **hm_v4 fair far-ARGMAX 0.316 [0.20,0.42] vs hn4 0.724 [0.60,0.86] =
  decisive regression of the current-data rebuild; hm_v4fw 0.713 [0.52,0.88] = full
  rescue by --far-weight 2.0.** No promotion; venue-diversity hypothesis UNTESTED at
  scale (the 7-game list was mostly already in training — see the 07-30 correction);
  decisive venue test = Dahua multi-venue reference-label (39 games) or new venues.
- **F-OP CONSTRAINT (effective 08-02): the 2-week borrow is OVER** — gaming-first gates
  back in force (FLEET.md): GPU work only behind the physical nvidia-smi no-game gate,
  queue+guard with yield/resume; prefer the server 1060 (these evals ran there).
- **Open follow-ups:** (1) upper90 detector read (218 far-GT frames exist; needs one
  dump/arm — server-1060 overnight); (2) if the v4fw line is pursued, its spc near-ceil
  0.947 (−1 ball) needs a look; (3) the fair ordering-collapse mechanism (evolved reference model
  on Chili 22,191→6,515 labels is the prime suspect) before any future current-data rebuild.
- Artifacts: `G:\ballresearch\op36\{v4_audit_table.txt, dump_*.log, v4eval.status,
  v4fair.status}`; dumps `G:\ballresearch\reference-label\cands_{spc,fair}_{v4,v4fw}.pkl`.

## 2026-07-30 (night) — EXP-OP-36 training LAUNCHED + verified producing

- **Store `crops_reolink_v4` COMPLETE + verified:** index_v3 `29a6f902f3cd6a7a`, 89,414
  items / 53,154 positives (ALL depth-recorded), 16 games — Hilton (5,110 rows) +
  Lakefront-0610 (5,052) IN; Upper_90 / spc / Iron-06.15 / `iron_ourloss_spans` OUT (hard
  verify gate PASS; composition in `G:\ballresearch\op36\verify_v4.log`). Build 10:12→19:22
  (DATASET 17:40: 85,358 reference-label samples / 50,246 pos; human +2,908/+692; GT-negs +456).
  Homes: server `D:\training_data\deploy\crops_reolink_v4`, staged
  `F:\test\staging\crops_reolink_v4` (16.44 GB), F-OP `D:\opstage\data\crops_reolink_v4`
  (trainer pinned the SAME sha = transfer verified).
- **arm 1 `hm_v4` RUNNING** (F-OP task `v4train`, started 20:13): epoch 1 in 12.9 min —
  loss 0.0103, val-crop 0.31 (1092/3518, fp 157), best.pt written, GPU 99%. **arm 2
  `hm_v4fw`** (`--far-weight 2.0`, seed 123, same index_v3) runs automatically after arm 1
  inside the same task.
- **RESUME POINTERS:** status `D:\opstage\v4train.status`; logs
  `D:\opstage\out\train_v4{,fw}.log`; ckpts `D:\opstage\runs\hm_v4{,fw}\best.pt`; build
  logs `G:\ballresearch\op36\{build,human,gtneg,verify}_v4.log`. **Next when arms land:**
  held-out spc-clip ceiling/argmax @R15m (EXP-BALL-46/-71 protocol; anchors hn4 0.965 /
  ctrl_cur 0.974 ceiling-far) + operator-scoreboard far containment (6 GT games) + upper90
  validation once Mark labels (EXP-OP-37). Verdict NEVER on val-crop recall. Full analysis
  + the corrected data premise: EXPERIMENTS "EXP-OP-36 PROGRESS".

## 2026-07-30 (midday) — EXP-OP-36 v4 dataset build LAUNCHED (+ corrected data premise)

- **CORRECTION (verified from build_reolink.log 07-01 + the cur pin):** of the 7
  "new-venue" games, 6 were ALREADY in hn4's training store; only Hilton-06.08 was absent
  (its per-video detections covered seg 1/25). Fixed by converting the archived AutoCam-GUI
  detections (F:\archive\ball_reference_label) to the canonical per-video jsonl contract
  (stride-4/top-20/floor .05; seg-mapping validated 97.3% on the Lakefront-home control) for
  **Hilton** AND **Lakefront-0610 away (Parma Town Hall Park)** — two genuinely-new venues.
- **v4 store `crops_reolink_v4` building on the server** (task `v4build`, chain
  `G:\ballresearch\op36\v4_chain.ps1`, isolated w2 checkout `G:\ballresearch\op36\repo` @
  ecf7aa6, status `G:\ballresearch\op36\v4build.status`): cur-chain recipe, 16-game pin
  (cur 15-pin + Hilton + Lakefront-0610 **− Upper_90**, now held-out per EXP-OP-37/
  DATA_INVENTORY), `--record-depth`, extended human-crop exclude (found + dodged a
  **270-crop Iron-06.15 leak that is INSIDE crops_reolink_cur/stab** — `iron_ourloss_spans`
  misses the default exclude regex), HARD leak+depth verification gate, then auto-stage to
  `F:\test\staging\crops_reolink_v4`. Launched 10:12, ~7.5 h → store ~18:00, staged ~20:30.
- **F-OP retrain queued** (tasks registered, run after the store lands): `v4pull` (training
  user; share auth) then `v4train` = **hm_v4** (exact cur/hn4 recipe: base 24, 40 ep, no
  patience, seed 123) then **hm_v4fw** (`--far-weight 2.0`, same seed/index) —
  `D:\opstage\runs\hm_v4{,fw}`, status `D:\opstage\v4train.status`. ~8-9 h/arm on the
  3060 Ti; arm 1 done ~05:00-06:00 07-31, arm 2 ~15:00 07-31.
- **w2 code:** `--record-depth` on `build_reference_label_dataset` + `build_human_crops` (ecf7aa6,
  1864 unit tests green). Eval protocol + arms pre-registered in EXPERIMENTS EXP-OP-36
  PROGRESS; verdicts on held-out spc ceiling/argmax + operator far containment, upper90
  reserved (EXP-OP-37), never val-crop recall.

## 2026-07-30 (morning) — EXP-OP-35 executed and CLOSED (NO-GO, high-yield negative)

- **v8 metric-consistent retrain DONE + evaluated the same morning.** Code (w2 b4dc883):
  `--world-model {homography,ray}` threaded through build_selector_labels +
  kill_test_selector (labels-metric consistency hard-fail, `--src-dims` for pkl dumps,
  ray `is_in_support`), `--feature-world-model` through replay_champion_chain / run-a;
  **upper90/Upper_90 added to HELD_OUT_TOKENS** (EXP-OP-37 game — note v7 HAD trained on
  Upper_90 05.10; v8 correctly drops it, 14 games / ~60.4k ray labels). Recipe
  `training/docs/selector_recipes/overnight_selector_v8.py`; server run 10:03→10:17
  (task EXP35_V8), export parity 8.3e-07.
- **RESULT (6 GT games, pooled events, dcB flags on both arms): v8ray vs the dcB2
  incumbent = far −0.079 (w15/l73, p<1e-4), mid −0.051 (w5/l28, p=1e-4), near −0.028
  (ns); worse than A0 in every band. Refactor canary dcB2 ≡ dcB EXACT (every band) —
  comparison clean.** Full entry: EXPERIMENTS.md "EXP-OP-35 CLOSED".
- **Conclusion (34+35 jointly):** correct meters lose BOTH piecemeal (34: far −0.046)
  and jointly retrained (35: far −0.079) — the planar metric's compressed far distances
  act as accidental variance regularization (raw ray range amplifies pixel noise near
  the horizon, EXP-OP-32); the ray model's value is the bounded DEPRESSION axis (dcB,
  shipped), not a tracking/selection distance metric. Full-stack constant re-tune on ray
  meters = low-EV, not scheduled.
- **State:** champion unchanged (selector_v7 + dcB). v8 artifacts banked
  (`G:\ballresearch\selector\selector_v8.{pt,npz}`, staged `F:\test\staging\exp35`; F-OP
  `D:\opstage\out\exp35\*` + `check_exp35.py`, net at `D:\opstage\ckpt\selector_v8.pt`).
  Server selector repo `G:\ballresearch\selector\repo` left on
  feat/operator-w2-stoppage-hold @ b4dc883 (prior feat/ball-selector WIP preserved in
  git stash "pre-EXP-OP-35"); F-OP `D:\opstage\repo` ff'd to b4dc883. NEXT: EXP-OP-36
  (running, above); EXP-OP-37 awaits Mark's upper90 labeling (guard live in code).

## 2026-07-29 (night) — four-lever arc launched (Mark: "do all 4, fastest to slowest")

- **EXP-OP-34 CLOSED (NO-GO, high-yield):** drop-in ray world model for the tracker loses
  decisively (far −0.046 vs dcB); vmax refit sweep REFUTES the speed-gate hypothesis
  (loosening = monotonically worse). Yield: the tracker's whole cost stack is CO-TUNED to
  the planar metric — correct meters need a JOINT re-tune, which becomes EXP-OP-35's
  design constraint (v8 = ray features + ray tracker together). Code: RayFieldGeometry
  (w2 29af184), --world-model/--vmax-scale (eb53d71).
- **EXP-OP-35 scoped:** build_features accepts RayFieldGeometry via duck interface; v8
  recipe mirrors overnight_selector_v7.py (server G:\ballresearch) with ray geoms
  end-to-end. Gate on human-GT containment (EXP-BALL-65 position-bias trap).
- **EXP-OP-36 data verified:** 7 new-venue 2026 games have video + polygon + full reference-label
  detections on F: (Western NY Flash, West Seneca, Irondequoit, BU15/Hilton Flaitz,
  Cleveland Force, Lakefront-home). Dataset build + far-weighted retrain = next.
- **EXP-OP-37 automatable half DONE (07-30 05:20):** upper90 hn4s4 dump complete (15/15
  parts, 22k active-play frames, D:\opstage\dumps\upper90_hn4s4 on F-OP); label set
  **`upper90__spans_heldout`** built + verified (320 contiguous span frames, 4×~32s spans
  across both halves, full-frame lossless strips) — live in the far-label UI for Mark's
  one-sitting labeling. Held-out guard: this game NEVER enters tuning. NOTE: the `video`
  share exposes ONLY `test`; F-OP schtasks need /RU training-user for share auth
  (SYSTEM = RC 16).

## 2026-07-29 (late) — #19 BUILT + DELIVERED (EXP-OP-32/33): ray-geometry depression-conditioned hold reverses EXP-OP-30, beats fd6 on mid (+0.02, robust). The far arc's gated dependency is RESOLVED.

## 2026-07-29 (late) — #19 built and working; depression-conditioned hold is the geometry-conditioned far lever

- **Mark supplied the rig** (height 10–15 ft, tilt ~22°). KEY: the render already recovers
  camera ORIENTATION from the polygon (`field_world_up`), calibration-free — so #19 only
  needed height for scale. Much smaller build than feared.
- **EXP-OP-32 (Phase A+B):** polygon tilt matches Mark's 22° (mean 23°, per-game 17–27° =
  mount varies per game); planar bow confirmed real+structured (edge-corr +0.67, under-near
  −28%/over-far +42%). Conditioning axis = depression angle (H-independent, bounded).
- **EXP-OP-33 (Phase C):** depression-conditioned hold REVERSES EXP-OP-30 — net ≥ fd6 every
  band, DECISIVELY beats fd6 on mid (+0.02, p≤0.013, robust across dcA/dcB/dcC). **dcB
  (depr≤7° full hold → ramp to 16°) = the geometry-conditioned far config** (fd6's far/near,
  minus fd6's mid drag, PER-GAME by construction). Code: w2 071cf25.
- **Practical delta over fd6 is modest (~+0.02 mid); strategic value = the correct geometry
  foundation** that also fixes the detector's size prior (shared linchpin).
- **dcB ADOPTED (Mark) + SHIPPED (w2 a4ec50d):** production `ball_select` defaults to the
  depression-conditioned hold (2.0 / depr 7→16); shared helpers in `cylindrical_view`
  (production == research math); hard-fail guard on artifacts without src dims; full unit
  suite green (1852 passed). fd6 superseded unshipped.
- **AWAITING MARK / NEXT:** (1) wire the ray ruler into the detector's
  `expected_ball_diameter_px` (detector-side linchpin half — needs selector retrain +
  validation, scoped next); (2) mgarch promote (unchanged, separate).

## 2026-07-29 (autonomous) — fd6 6-game verification done; far arc closed; #19 is the next lever (needs Mark)

## 2026-07-29 (autonomous) — fd6 6-game verification done; far arc closed; #19 is the next lever (needs Mark)

- **fd6 CONFIRMED at 6-game power (EXP-OP-31):** the two new GT dumps (fair0530,
  lakefront) landed; pooled far containment over all 6 Reolink games = **+0.026,
  p=0.0025** (mid/near non-significant). fd6 is a shippable, reversible interim far
  lever — a config knob, no retrain, no labels.
- **The per-game split confirms Mark's geometry thesis, MEASURED not argued:** fd6 helps
  games with far-containment headroom (spc +0.064, chili +0.041, fair0530 +0.048) and
  slightly HURTS the two already at ceiling (pitmust −0.004, lakefront −0.037). A fixed
  global far-hold constant flips sign with the game's geometry — exactly why the durable
  form must be per-game / geometry-conditioned (#19).
- **Quick-cycle far loop is fully closed** (EXP-OP-24→31): fd6 banked + verified, far
  problem mapped (54% selection / 46% detector), EXP-OP-30 proved continuous conditioning
  can't be prototyped on the bent ruler. **Converged on #19 (lens-compensated distance)
  as the SHARED LINCHPIN for detector + operator** — a foundational build where Mark's
  camera-rig knowledge is load-bearing (see DECISIONS (y)). NOT an autonomous overnight
  sweep; awaiting Mark's rig params or a scoped pose-from-polygon prototype gate.
- **fd6 VISUAL GATE PASS (EXP-OP-31, vision-verified):** rendered fd6-vs-A0 stacks on the
  two max-divergence windows. spc "better": A0 parked on a corner flag off the play, fd6
  holds the game in frame (dramatic rescue). lakefront "worse": fd6 over-pans toward the
  far goal, ball drifts to the edge, but still on the field (mild). Tails are asymmetric —
  big wins, small losses — favoring ship. Clips: `D:\opstage\clips\*_compare.mp4`.
- **STILL AWAITING MARK:** (1) fd6 final ship go (visual gate passed — clips sent); (2)
  #19 approach — rig params vs. prototype pose calibration; (3) promote mg_ctrl (mgarch)
  to champion (EXP-OP-19 gate PASS, now a clean Dahua-robustness-only call, separate from
  far).

## 2026-07-28 (overnight, autonomous) — P5 fit banked; breadth dumps running

## 2026-07-28 (overnight, autonomous) — P5 fit banked; breadth dumps running

- **P5/W5 fit harness built + first fit BANKED (EXP-OP-21):** three game-split fits on
  F-OP CPU. A single GLOBAL planner config (found by fit-on-pit) improves ALL THREE
  families (spc +0.016, fair +0.011, pit +0.010) — the shipped planner has modest
  composite headroom; direction = calmer pan + slightly wider zoom. Generality
  confirmed, no venue memory. **Referee gate (07-28): SAFE (zero decisive regression on
  all 3, both instruments) but NOT a win — the composite gain was containment (wider
  zoom) and does NOT translate to human-GT capture (spc centering slightly down). The
  gate caught composite-containment gaming. Capture-only re-fit (07-28) CLOSES it:
  the shipped CENTERING tuning is already near-optimal (capture-only gains ≤+0.02, no
  transfer) — the composite "global win" was widening. P5 base-follow fit = NEGATIVE.
  W5 re-scopes to re-fitting after tracker/champion changes + the W2 FSM knobs, not the
  base follow.**
- **Breadth GPU dumps RUNNING** (Chili + PitMustangs hn4@s4, ~14h, ETA ~midday 07-28) —
  doubles the far-event pool so this session's raw-but-not-decisive far results
  (arm M, mgarch far, the P5 fit) can be re-read to decisive. First chunk was slow
  (CPU shared with the P5 fit); back to ~22min/chunk now the fit is done.
- **STILL AWAITING MARK: promote mg_ctrl (mgarch) to champion?** (EXP-OP-19 gate PASS).
  Everything else is self-driving: when the breadth dumps land I build composites +
  pooled far reads + gate the P5 config.

## 2026-07-27 (night, same session) — #21 gate PASSES; mgarch promotion package awaits Mark

- **DECISION FOR MARK: promote mg_ctrl (mgarch) to champion?** The #21 gate re-anchored
  on the archived unseeded ckpt (EXP-OP-19) PASSES both primary-family legs: zero
  decisive regression vs the current champion on spc+fair, far substantially up (spc
  0.441->0.707, fair 0.525->0.751), fair near/mid up too; PIT confirmation banked (0.644).
  The one soft cell (spc near, one 4.4s event, not decisive) is W3 stage-1's target.
  Nothing auto-promoted — awaiting Mark's promote/hold call.
- **W3 stage-1 sweep DONE (EXP-OP-20):** arm N (near-entry) CLOSED — the mgarch 4.4s
  near failure is a SUSTAINED emission gap (0.452 unchanged to k=4), which entry cost
  cannot touch; the near fix re-points to miss-EMISSION or W2's coast-policy (already
  built). Arm M (margin) shows a raw fair-far gain (+0.11 @ k=0.5, toward AutoCam's
  0.857) with no decisive regression but overcorrects at k>=2 — carried as a far
  candidate, not shipped on raw. No arm referee-decisive (power).
- **NEXT (in order): (1) enable W2's coast voter + read jointly (the real near-cell
  owner) — arm M @ 0.5 folds in as a far candidate; (2) surface the #21 promotion to
  Mark [DONE, awaiting his call]; (3) W4 fair-far still the beat-target (arm M is a
  down payment); (4) P5 imitation fit (composite + nulls complete).**
- **Fortnite-OP is the GPU + CPU workhorse for ~2 weeks** (Mark): overnight dumps ran
  ~7 h/game decode-bound; CPU reads 6 min. The 4070 stays off the tailnet (its seed-1
  ckpt stranded — archived ckpt used instead, one checkpoint for all legs).

## 2026-07-27 (morning, same session) — EXP-OP-16: P0 composite re-anchor BANKED on F-OP

- **The P0 table exists** (EXP-OP-16; artifacts G:/ballresearch/operator/p0_fop/). All
  three certification anchors passed on FORTNITE-OP (fixture to the digit; EXP-OP-14
  cells reproduced exactly; full chain = 6 min wall — F-OP is a certified analysis node,
  worker Python313 env suffices, no uv needed).
- **Headline 1 — the fair-far story reverses:** with the remap-recovered AC reference,
  AutoCam's fair far = 0.857 vs our 0.525 (the 07-19 "0.68 vs 0.05 wind" claim was the
  timebase bug). W4's beat-far target is fair-far; spc far is par (F ahead).
- **Headline 2 — F@0.20 promotion (P2) BLOCKED:** F's mid dip goes DECISIVE vs AC on
  fair (d −0.48, p_mag 0.029), an F-introduced AC loss — pre-registered action fires,
  P4's mid-path investigation moves ahead of P2. F's far BEAT gains stand on all three.
- **PIT mgctrl provenance confirmed by reproduction** (0.644 ALL = the banked anchor);
  #21 gate: spc PASS + PIT re-anchored, fair leg BLOCKED on the offline 4070
  (mg_ctrl_seed1 ckpt + its fair dump both live only there — relay on its return).
- **Instrument gap found:** composite MATCH nulls collapse to 1 event (dense frames vs
  the gap-64 unit) on ALL games incl. EXP-OP-14's banked spc nulls — match-side
  verdicts unevaluable until a block-based null unit lands (amendment queued,
  pre-register before the next match-side verdict).
- **P1 composition read: NEGATIVE, closed** (EXP-OP-17, pre-registered same morning):
  mgF far 0.597 < mgctrl 0.724 / F 0.669 — the far levers don't stack; single arms
  stand. Nugget: the filter fixes mgctrl's near static-park (med 3612->189) — a W3/P4
  input.
- **Fair-mid mechanism FOUND (EXP-OP-18): re-solve commitment, not deletion** (44/46
  confident-T elsewhere; truth deleted 1/46; survives filtering at 16/46 provable).
  W3 stage-1 commitment arms = the P2 gate; the fair-mid cell is a new zero-click
  primary read for them. spc's milder dip is planner-side (different mechanism).
- **NEXT (in order): (1) W3 stage-1 arms build + the near-scramble LABEL ASK (~100
  clicks, Mark) — scored on near-scramble + fair-mid + the 4.4s class; (2) #21 fair
  leg + fair-mgctrl when the 4070 returns (relay ckpt/dump); (3) W4 re-target to
  fair-far (AC 0.857 vs 0.525 = the real beat-far gap); (4) P5 imitation fit now that
  the composite + nulls are complete.**

## 2026-07-27 (overnight) — EXP-OP-15: trim remap verified; legacy jsonls admissible; fair re-run CLOSED

- **EXP-OP-13's breakthrough executed and banked (EXP-OP-15).** The legacy Reolink
  viewport jsonls are genuine AutoCam tracking on the TRIMMED timeline: spc remaps onto
  the validated aim at r 0.971 / med 27 px over 80,565 frames (run-to-run identity
  level); the true offset is 60s x ACTUAL fps (1164, not the addendum's 1200 — matters
  at the ±20 fr gate window). fair: offset confirmed to 1 frame, r 0.981 (naive 0.165);
  fair's fresh aim confirmed a 0-usable-row stub, and the **fair AutoCam re-run is
  CLOSED as unnecessary** — fair's first-ever tier-3 comes from the remapped legacy
  (E2E composite banked-able: 92,844 rows).
- **Admission implemented ((x); code @ w2 3f05c85):** predicted-offset remap (ball-GT
  fits are follower-lag biased — measured −32 fr on spc), pooled r >= 0.70 on >= 100
  anchors + 60 fr fit-drift gate, per-seg r recorded as provenance with NO per-seg floor
  (the pre-registered per-seg 0.7 gate is unpassable BY THE VALIDATED AIM ITSELF on
  sparse anchors — spc seg9 aim r 0.18; mechanism documented, amendment pre-registered
  before the fair admission run). Raw CLI aim captures ({xy,f} + console noise) parse
  directly; spc-from-aim reproduces EXP-OP-14's composite to the row (81,444/607).
  mypy clean; suite 1836 green; both branches pushed.
- **Next session:** (1) server-side P0 composites (spc/fair with view sets; PIT) +
  split-half nulls -> the A0 / F@0.20 / mgctrl re-reads; (2) scoreboard auto-AC arm:
  wire the remap loader or suppress on Reolink (EXP-OP-14 report note + (x) reminder);
  (3) then P1 (mgctrl x F composition + #21 fair leg close-out under the composite).

## 2026-07-25 (night) — W1 TABLE BANKED; W2 built; goal re-anchored Reolink-primary ((t))

- **EXP-OP-06 = the arc's scoreboard.** Headline: MATCH on the primary family is already
  true within power (SPC: no decisive cell either way vs the corrected AC reference);
  BEAT-far is open; PIT-Dahua decisively behind (supplemental floor row per (t)).
  Headroom: far interpretation (GT−B ≈ 0.38) ≈ 2× input (B−A = +0.18) on spc. Lookahead
  DEAD (3-family Run D). Pixel-ceiling NOT confirmed (0.647 candidate-present on Dahua
  far failure views). fair AC cells PENDING an AutoCam re-run (07-11 run was a stub).
- **W2 stoppage-HOLD BUILT** (`feat/operator-w2-stoppage-hold` e8f6f4d, 1803 tests):
  trajectory/2 seam + LIVE/HOLD/REACQUIRE FSM (off-by-default bit-identical) + the
  candidates/1|2 gate fix. Next: tune vs this table.
- **Day's protocol catches:** AC legacy jsonl banned (EXP-OP-05 retraction); dump
  provenance mandatory (EXP-OP-04); (h) hold unit recovered + amended; seed-2 trained
  (0.433 best-val); mg_ctrl spc/fair dumps for the #21 gate running overnight on the 4070.
- Ops scars for FLEET: 3-way GPU dump thrash (single-owner re-proven); PS-remoting
  double-hop cannot reach shares (scheduled-task pattern is mandatory); decode-bound
  dumps ~20min/chunk regardless of GPU tier; 4070 laptop trains ~2.5× slower than the
  FLEET table's estimate (measured 4h20 for 40ep).

## 2026-07-25 (pre-dawn) — W1 scoreboard instrument DONE + first reads (EXP-OP-01/02)

- **W1 instrument landed on `feat/operator-w1-scoreboard`** (455771d): pre-registration
  (EXP-OP-01) committed BEFORE numbers; `operator_metrics.py` + `operator_scoreboard.py` +
  19 tests; **fixture reproduces EXP-BALL-72 to the digit** (0.542/450, 0.759/207, n=640 —
  count drift resolved: 500+140). Server checkout `G:/ballresearch/operator/repo`.
- **First per-band cells (PIT-GT, descriptive):** AutoCam's ENTIRE edge is far framing
  (far capture@600: champion 0.481 vs AC 0.965; original-500 far: 0.303 vs 0.968). The
  **champion WINS mid** (0.640 vs 0.426). Near unmeasured (n=1 — div-sampling has no near).
- **Null calibration did its job:** velocity/reversal/hold on PIT are underpowered as-is —
  only 7 events bear framing information (7 original segments + 135 ext-div singletons).
  **OPEN: (h)-vs-measured stoppage discrepancy** (whole-event swings ≤400px: 1 of 7, not 4
  of 7) — recover (h)'s exact swing computation before any W2 hold read (EXP-OP-02 corrected
  entry has the measured swings).
- **Provenance catches:** spc/fair banked campaths are 07-09/10 (pre-v7, STALE as arms) —
  viewport-v1 cells wait for Run A replay through the current champion. PIT has NO ball GT
  (0/650) — Run B is spc/fair-only.
- **Next session:** (1) recover (h)'s stoppage computation → pre-register reconciled hold
  units; (2) referee integration for per-band dual-rule reads (far-gap + mid-win formal);
  (3) oracle ladder A/B/C/D build + runs (A regenerates v1-family champion campaths);
  (4) #21 Dahua-refresh may TRAIN (promotion still blocked on the full W1 table + nulls).

## 2026-07-24 (overnight) — VIRTUAL OPERATOR arc OPENED; geodet MERGED to main; W1 scoreboard is the first artifact

- **ARC KICKOFF (Mark's brief 07-24 + approved plan):** the goal — "broadcast-quality ball
  tracking that matches AutoCam near/mid and beats it far" — is bindingly about WHERE THE
  VIEWPORT LOOKS (DECISIONS (k)): a virtual camera operator. The detector arc stays CLOSED.
  Workstreams: W1 goal scoreboard + oracle-replay headroom ladder (A/B/C/D) → W2 stoppage-HOLD
  (task #20) → W3 loss discipline (miss-cost sweep + never-pan-on-coast policy) → W4 far-play
  framing (consumes task #19 ray-geometry) → W5 operator-imitation parameter fit. Parallel GPU
  lane: task #21 Dahua-refresh (may TRAIN, may NOT promote before the W1 table lands on the
  current champion — no-straddle rule). Plan: `~/.claude/plans/kickoff-the-virtual-glowing-pancake.md`.
- **git:** `feat/geometry-conditioned-detector` MERGED to main (`ca5e178`) under the hard gate:
  referee hashes `4a0d63e` (compose_verdict rule-set) + `ac1f42c` (statistical referee v3) both
  reachable from main and still cited in DECISIONS; CURRENT STATE and CLAUDE.md rule 8 intact;
  ruff + mypy + 1756 unit tests green. Conflict stance recorded in the merge commit. Closed
  branches (geodet, `exp/detector-diff-encoding`, `experiment/wind-noise-reduction`) are never
  resumed. New worktree `soccer-cam-operator-w1` on `feat/operator-w1-scoreboard`.
- **Standing rules for the arc (Mark, 07-24):** (1) the W1 table is the FIRST artifact — no
  workstream builds before it exists. (2) Lookahead is PRICED before built (W1 Run D; the
  EXP-BALL-40 autopsy: v1 died on an untrustworthy interpolation target + an unstudied window
  + a pre-referee instrument; today's tracker is already globally non-causal, so the windowed
  re-decision build is PLANNER-side). (3) "Match/beat AutoCam" is defined empirically: AutoCam's
  focus coordinates are scored against the same human GT views in every scoreboard cell; match =
  within the cell's split-half null band, beat = decisive under the dual rule on shared events.
  (4) The miss-cost sweep gets its real task number when W3 is specced (the brief's "#16" was
  not a docs number).
- **FLEET.md created** (roles/orchestration from the kickoff brief §6) with the CPU amendment:
  the server CPU is slow/low-spec — CPU-heavy batch analysis (replay sweeps, oracle ladders,
  fits) runs on the 4070's fast CPU after staging inputs local; the server owns chains and
  light reads; the host laptop stays the product oracle.

## 2026-07-22 — polygon store CLEAN + geometry-conditioned detector plan approved; Phase 0b audit numbers in

- **ACTIVE EFFORT: geometry-conditioned detector** (Mark: use the camera↔field relationship in
  training for ball size / far-near-aerial). Plan approved 07-22 (phased, gated; branch
  `feat/geometry-conditioned-detector`, worktree `soccer-cam-geodet`). Grounding: EXP-BALL-66 —
  optics are near-deterministic (size↔polygon r≈0.9, near≈3.5× far, Dahua vs Reolink ≈1.5×
  cross-camera spread) but the selector can't use geometry (64/65 zero-sum); the detector trains
  on ONE geometry today (SET_POLYGONS→0527) so the channel needs multi-geometry data.
  **Promotion gate = product VIEWPORT vs AutoCam** (frozen GT v1 viewport sets, match-or-beat +
  no swing regression; same comparison on the held-out Dahua game) — detector recall numbers are
  diagnostics only (Mark 07-22).
- **Phase 0b audit (07-22): human Dahua labels ≈ ZERO** (reolink 4,227 clicks/74 sets + ~1,613 in
  legacy-named reolink sets; dahua 4 clicks). → Dahua training labels = **reference-label** (Mark's
  call; standing conf+in-field+corroboration filter). **39/47 confirmed-polygon Dahua games have
  AutoCam detection jsonl** (~100–550k det-lines each) — ample. **Aerial labels: NONE exist**
  (no kick-criteria sets ever labeled) → aerial is a thesis note this round, not a gate.
  Full numbers: `G:\ballresearch\geodet\audit.{log,json}`.
- **Polygon store is CLEAN (prerequisite done):** every non-excluded game passes the geometry
  check; 39 polygons human-confirmed via the field editor (mounted at `/api/fieldv2` +
  `/static/field-edit.html`, deployed 07-22, lint fixed after a red main). 4 inverted-2024
  polygons + 8 malformed traces repaired via the ONE repair pipeline; house/`camera__`
  recordings excluded (see DECISIONS 2026-07-22). Picker: 103→68 real games.
- **FORTNITE-OP guard hardened after a crash**: a dead presence-beacon read as "idle" and let
  training contend with live Fortnite → box crash. Guard now keys on the PHYSICAL signal
  (game process holding the GPU via nvidia-smi → yield unconditionally); stale beacon fails
  safe to "present" + auto-restarts; verified live against a running game.
- Selector arc CLOSED: v7 stays champion (EXP-BALL-64/65/66 — fd+db is net-negative pooled over
  13 games; near belongs to the tracker). Next selector lever, if any, is tracker miss-state
  dynamics, not features.

## 2026-07-19 — overnight verdicts: σ=5 REJECTED, diff5 = ceiling-parity/ordering-worse, stab/cur pair design; wind A/B #1 = no-op at moderate wind

- **BandStabilizer landed** (EXP-BALL-57): per-frame band wind-alignment through every consumer
  (`--stabilize` in detect/build/mine/eval/dump), tests + full suite green, pushed.
- **Wind A/B #1** (hn4 raw vs stab, windy Fairport seg8, 175 human GT): ceilings IDENTICAL —
  stabilization is a no-op at ≤17 px excursion. Decisive tail test awaits Mark's gust-set labels
  (seg7/seg11 sets built from a 1 Hz excursion scan, vision-verified active play; first seg15/16
  attempt hit the post-whistle bench period — Mark caught it).
- **Whole-game windy Fairport vs AutoCam** (hn2 dump replay, 82 reachable GT): OUR 0.683 R15m /
  1.3 m median vs AutoCam viewport 0.050 / 47 m. Wind breaks AutoCam far harder than us.
- **sig50 (σ=5): rejected** on three reads (EXP-BALL-58); σ=4 confirmed. Laptop DirectML eval
  path certified against server anchors to the digit.
- **diff5: ceiling ties hn4 (0.965 far), far ordering worse** (EXP-BALL-59) — encodings don't pay
  on clean data; the stabilized twin round is their last stand.
- **v2 twin unreproducible** (label drift; hidden 4x human upweighting in v2; gtneg drift; 05.10
  archive corruption found + repaired from D: originals) → **stab/cur PAIR design** (EXP-BALL-60):
  crops_reolink_stab (built, patched) vs crops_reolink_cur (building), ctrl_stab/ctrl_cur queued
  on FORTNITE-OP (jobs 004-007) behind ph1v2. Guard v5: 2-consecutive-poll activity requirement
  (an idle Roblox client's 4-min telemetry blips reset the resume cooldown ALL EVENING — 5 h queue
  stall) + FIFO-by-name (mtime FIFO ran 002 before a regenerated 001).

## 2026-07-18 — CONTROL VERDICT: confound CONFIRMED (ceiling reproduced to the digit); re-runs live

hm_ctrl on the restored v2 store: ceiling 0.970/0.965-far/1.0-near = hn4 EXACTLY; near-argmax 0.895
exact. Batch (EXP-BALL-51/52/53) formally VOID. NEW: far-argmax seed variance is +-0.04-0.08
(ctrl 0.261 vs hn4 0.339, identical protocol+data) -> ceiling-far is the stable gate; argmax claims
need seeds/replicates (--seed flag added; seed recorded in ckpt metadata). Re-runs on v2 data
dispatching through the FORTNITE-OP queue (diff5 running, sig50 + ph1v2 behind); server = evals
(eval_tag.ps1) + multi_dump corpus filler. Also: 1060 dump batching impossible with current export
(static batch dim); sweep_encoding.log hn4-baseline section is stale/unreliable — hn4 anchors come
from EXP-BALL-46. Guard v4: activity-based game detection (zombie Roblox client blocked the queue
overnight — name-match alone insufficient).

## 2026-07-17 — CONFOUND FOUND: the batch trained on hn5-mutated data; CONTROL was queued (EXP-BALL-55)

Mark flagged the 0.93-cluster as systematic, not scatter. Root cause: the hn5 chain MUTATED
crops_reolink IN PLACE (-480 GT-guarded negs, +782 corroboration negs) — df3/sig30b/ph1 all trained
on hn5-poisoned data, not hn4 recipe data. Control (hm_ctrl) now training: exact hn4 protocol on the
restored hn4-era store view (train=77,916 verified = hn4 log). ~0.965 far ceiling => batch VOID,
re-run levers on clean store; ~0.93 => investigate seed/code. Readout ~07:00 07-18. Also EXP-BALL-54:
the val-crop proxy fully INVERTS on this batch (0.410 proxy = mid held-out; 0.368 = best) — demoted
to training-health signal only; never select/promote on it. Durable fix queued: versioned store
indexes, no in-place mutation.

## 2026-07-16/17 — brief-lever batch (results PENDING control validation, see EXP-BALL-55): df3 / sig30b / ph1 all below hn4

Three single-lever experiments off the external brief, all trained + held-out-swept in ~36 h
(EXP-BALL-51/52/53, full table in 53): **diff3 encoding** (far argmax 0.339→0.209), **fixed σ=3**
(→0.235), **ph1 person head** (→0.226 ep20 / 0.270 resumed; near preserved at 0.895). None beats
hn4; the val-crop proxy is now fully discredited (its ordering anti-correlates with held-out).
Every new run's ceiling (0.93–0.939) sits below hn2's 0.948 → **next: a plain hn4-recipe CONTROL
re-run to size unseeded run-variance before interpreting lever costs or funding the next lever.**

Infrastructure landed on `exp/detector-diff-encoding` (PR #111, ready to merge): σ-precedence fix +
depth guard (EXP-BALL-50: the old σ sweep was void), EncodingPrelude (in-graph, ONNX contract
unchanged — 0.0-delta parity vs shipped hn2 on real frames), `load_detector_checkpoint` everywhere,
`--patience` (saved ~4 h on its first run), `--person-sidecar` masked multi-task loss, module-level
dataset variants (Windows spawn pickling — would have killed dyn-σ too), conftest torch/ort import
fixes (2 latent failures). ph1 sidecar built WITHOUT a store rebuild (yolo26n on stored gray crops,
never-upscale + two-scale recipe, vision-calibrated; 100% train coverage; D:\ph1 on FORTNITE-OP +
staged copies). FORTNITE-OP recommissioned as a second trainer (3060 Ti, ~12 min/epoch; crashed once
under kid-gaming load — WinRM listener rebuilt via SMB service trick; idle-gated night training
works). Customer-iGPU floor measured (Iris Xe, DirectML, native band): **75 h/game = 3.1× OVER the
24 h budget** — FP16 is the first lever when speed work resumes (per Mark: after accuracy).

## 2026-07-15 — σ-footgun fix (PR #110), σ sweep VOID, diff3 encoding landed + POC-verified

External optimization brief (archived to F:) reviewed against the repo; accuracy items adopted,
speed items dropped per Mark (offline batch product; capacity cuts rejected — recall is the problem).

- **PR #110 (`fix/sigma-cli-precedence` → `fix/selector-planner-review`):** CLI `--sigma` now WINS over
  the store summary (was silently overridden — EXP-BALL-50); `--dynamic-sigma`/`--far-weight` hard-fail
  on stores whose positives lack `depth` (`crops_reolink_dyn` is only partially depth-recorded:
  21,133/45,164). **The σ sweep is VOID:** `hm_sig30` trained at σ=4 (an hn4 replica); σ=2.5 never ran.
  Re-run corrected after the multi-game hn2/4/5 dump batch drains the GPU.
- **diff3 input encoding landed on `exp/detector-diff-encoding`** (stacked on the σ-fix branch):
  `EncodingPrelude` computes `(g_t, g_{t-1}-g_{t-2}, g_t-g_{t-1})` IN-GRAPH — the ONNX contract stays
  raw gray frames, `ball_detector.py` untouched; `load_detector_checkpoint()` (geometry inferred from
  the state dict, encoding from ckpt metadata, `--base` mismatch = hard error) now used by trainer
  resume, export, eval_detector, dump_game_candidates, mine_hard_negatives. `--input-encoding
  {gray3,diff3}`, default byte-identical (tested: gray3 prelude is the literal identity).
- **POCs (laptop, real Spencerport footage):** (1) export CLI round-trip of a diff3 ckpt — parity
  5.96e-08, Sub/Concat ops in-graph, input still `frames (1,3,h,w)` dynamic, metadata_props stamped;
  (2) vision-checked diff panel at f553 seg-2 (struck ball, ~45 px/frame vs the tree line): ball nearly
  invisible in gray_t, isolated high-contrast ± blobs in both diff channels
  (`C:\Users\markb\Videos\soccer-cam-eval\spencerport\poc_diff3_f553.png`). Jmot is NOT re-trodden:
  it was |Δ|(polarity-blind) ADDED as a 4th channel and ignored (≈J); diff3 is signed and REPLACES the
  redundant frames. Motion is informative at ball scale (MOG2: ball in 89% of unlearned motion blobs).
- **Customer-iGPU floor measured (Iris Xe i7-1270P, DirectML, native 1552×7680 band, shipped hn2):**
  ~7-8.5 s/inference, ~10 s end-to-end per inferred frame → **75 h per 90-min game vs the 24 h budget
  (3.1× OVER)**. Decode is fine (106 ms/src-frame). Speed levers (FP16 first) queued AFTER the accuracy
  waves per Mark; target-tier question open.
- **Next:** train df3 from scratch on the hn4 recipe when a GPU frees (multi_dump running) → G1
  (Spc-clip ceiling/argmax vs cached cand_hn4, frame-aligned grid). Then ph1 (person head via sidecar
  annotations on stored crops — no store rebuild; supervision from yolo26n on crop patches, masked loss).

## 2026-07-10 (evening) — side-pan STRETCH root-caused and fixed (crop truncation)

- Mark on the first full-game render: "stretches/warps the picture when it scrolls to the side."
  Measured over the whole Spencerport camera path: **10% of frames width-truncated (median ×1.18,
  ×3.1 at the field ends), 33% height-truncated (up to ×5)** — `build_leveled_pano` spanned only the
  field polygon + 8/12° margins and `crop_box` CLAMPED view windows at the pano boundary; the
  clipped crop resized to 1920×1080 IS the stretch. Inherited verbatim from the render branch (the
  byte-parity proof holds; the defect predates the port and every prior clip Mark reviewed sat in
  untruncated mid-field windows).
- Fix (bb6bbd8): pano az/el footprint from the SOURCE BORDER under the leveling rotation (∪
  polygon), and `crop_box` SHIFTS windows to fit instead of truncating — the camera stops at the
  source edge (broadcast behavior; the extreme corner shows the honest black source edge instead of
  a ×3 smear). Numeric re-check: **0.0% truncated frames**; regression test added; suite 1545.
- Vertical-stack A/B on the worst corner window (g 32600–32960) delivered to Mark; **v2 full-game
  render launched** (parts → concat → auto-stage to F:\test = T:\spc_fullgame_ours_v2.mp4 + ntfy).

## 2026-07-10 (later) — ONE homegrown path: detect/select/plan/render are THE product pipeline

- Mark: "ONE PATH THROUGH OUR HOMEGROWN CODE", modular via config — any step independently
  swappable. Landed (see DECISIONS 2026-07-10): the champion stack moved into
  `video_grouper/inference/` (`world_geometry`, `iso_warp`, `ball_detector` = ONNX heatmap net,
  `ball_selector` = features + numpy listwise net, `ball_tracker` = physics Viterbi + RTS);
  training modules are re-export shims. New `ball_select` step replaces the old Kalman `track`
  step; `ball_detect` internals swapped from the YOLO-tile detector to the heatmap candidate
  detector (licensing plumbing unchanged); the renderer's internal camera brain (`_tick` + camera
  modes + pan smoother) is DELETED — `render` requires the `camera_path/1` artifact, hard error
  if missing. `homegrown` preset = stitch_correct → field_detect → ball_detect → ball_select →
  plan_camera → render; legacy `[BALL_TRACKING]` configs migrate.
- Export CLIs with built-in torch-vs-product parity checks: `export_ball_detector` (ckpt → .onnx,
  sigmoid baked in, dynamic H/W) and `export_ball_selector` (.pt → selector_net_npz/1).
- Suite rebuilt around the new surfaces: 1,544 passed (old `_tick`/YOLO/Kalman tests replaced by
  command-mode render, heatmap detector, physics tracker, numpy selector, ball_select step tests).
- **E2E VERIFIED (same day):** hn2 → `ball_detector_hn2.onnx` (parity 1.3e-07) and selector_v5 →
  `selector_v5.npz` (parity 3.6e-07) exported on the server; `run_pipeline_chain` drove the four
  REGISTERED steps on Spencerport segment 6 (raw 8K segment → broadcast.mp4, exit 0: detect 29 min
  via DirectML, select 3 s, plan <1 s, render 13 min). Cross-check vs the champion replay
  artifacts on the same global frames: **benchmark containment IDENTICAL (human 41/42 = .976,
  autocam-tier 75/75 = 1.000 for both), adjudicated-window camera centers differ median 4 px**;
  divergence exists only in unmeasured dead-ball stretches (expected — features normalize over the
  dump scope: full game vs one segment). Rendered frame vision-checked. The shipped chain
  reproduces champion viewport quality.
- Server venv note: onnxruntime → onnxruntime-directml 1.24.4 (uv pip, ad-hoc — declare properly
  when the runtime deps are formalized); `create_session` provider chain is CUDA → DML → CPU.

## 2026-07-10 — PRODUCTION renderer shipped + parity-PROVEN (aab7633)

- Per Mark's directive the dumb-renderer architecture is now product code on `feat/ball-selector`,
  not eval scaffolding: `camera_planner` moved to `video_grouper/inference/` (training shim
  re-exports), new `plan_camera` pipeline step (trajectory → `camera_path/1` artifact, registered:
  detect → track → plan_camera → render), and the shipped `RenderStep` gained
  `render_camera_path_key` — with a command stream present, `_frame_view(command=...)` bypasses the
  internal camera brain entirely and executes {center_px, hfov_deg} with feasibility clamps only
  (yaw/pitch limits, zoom-scale round-trip so the planner's hfov is final).
  `training/cli/render_camera_path.py` is now a thin wrapper over the production module (full-video
  mode IS `_render_video`; clip mode shares `_frame_view`/`_warp_frame`). 6 new tests; suite 1555.
- **Parity proven byte-for-byte:** the adjudicated Spencerport window 36668–36988 rendered through
  the old render-branch worktree path vs the new production path (both CPU-decode) diffs at
  **px-max=0 across all 320 frames** — the production renderer is exactly the code that produced
  every clip Mark has reviewed. (An earlier avg-1.66 diff was isolated to NVDEC-vs-CPU decode
  color conversion: raw source frames differ 0.11 mean between decoders; render math contributes
  zero.)
- Full-game Spencerport render (3-way parallel, restarted 06:23) in flight ≈4.7 fps/part, concat +
  staging watchers armed; YouTube upload still blocked on Mark's OAuth re-consent (both tokens
  expired — Testing-mode 7-day limit). Dahua angular-norm A/B re-dump alive but CPU-starved behind
  the render (~60 min/chunk); resumes full speed when the render drains.

## 2026-07-09 (evening) — camera PLANNER built + planned path SCORED pre-render

- Dumb-renderer split (Mark): planner owns ALL camera intelligence (AutoCam-calibrated aesthetics,
  minus the render branch's defensive input-cleaning our track obsoletes); renderer will execute
  {center_px, hfov_deg} with feasibility clamps only. `camera_planner.py` + `plan_camera_path.py`.
- **The PLANNED camera scores as well as the raw track — cinematography cost ~zero:** Spc human-tier
  .834 fixed-ellipse / .815 planned-view (n=1,261, now every label, not just grid-adjacent; 17-19
  loss windows); Iron .609/.572 (n=573; 9-12 windows). Planner smoothing + coasted upsampling absorb
  grid jitter; failure geography unchanged. Architecture validated end-to-end as pure data.
- Next: dumb render driver (cylindrical primitives from the render branch worktree, clamps only) ->
  first clips on the calibrated windows -> vertical-stack vs AutoCam's existing Spencerport render.

## 2026-07-09 — held-out failure surface FULLY adjudicated: 29 real losses, 4 excused

- Mark completed `spc_lastwindows_spans` (166 labels: 97 ball / 55 not_visible / 14 obscured — the
  high invisible count matches the blocky-source finding: those windows are where the camera's
  encoder degrades under motion).
- **Final table (all 33 held-out loss windows): 29 REAL losses of a visible ball (15 far / 14
  near), 2 marginal, 2 evidence-limited** (one 13-second window where NOBODY could resolve the
  ball — 32/32 not_visible — downgraded from our-failure to evidence-failure; one all-obscured).
  Spencerport fails FAR (14/19), Irondequoit fails NEAR (9/10). Zero unadjudicated windows remain.
- Phase-6 scoreboard: every ball-state change is now scored as "how many of the 29 windows did it
  fix" — replayable in seconds off cached dumps.

## 2026-07-08 — MARATHON COMPLETE (15/15); v5 net; whole-game held-out: Spc near .60→.71

- **Marathon finished 02:08** — all 15 training games dumped; held-out Spencerport + Irondequoit
  dumped 07-06/07 (queue-swapped ahead per viewport-first priority). Supervision built for all 15
  (~44k frames); **v5 net trained on 41.5k frames/14 games** (`selector_v5.pt`; pittsford0601
  supervision landed one run late, in for v6).
- **Whole-game held-out, champion config** (learned emission + static_w 2 hybrid + p_none miss +
  phys σ5 + bridge 2): **Spc NEAR .602→.707 (v4→v5), FAR ~.58, benchmark-human .782, 23 loss
  windows**. Iron re-scored on Mark's new 270-label our-loss GT (adversarially placed ON our failure
  windows — expected to read low): bench-h .571, 10 loss windows.
- **Best-of viewport benchmark live** (`build_viewport_benchmark` + `replay_fullgame --benchmark`,
  Mark's design): tier-A human labels + tier-B AutoCam self-consistent detections (calibrated
  .94-1.00, EXP-BALL-33); benchmarks + per-game scorecards across all 17 games; hybrid verdict:
  static_w=2 free win, alpha rejected (doubles teleports).
- Instrument calibration (EXP-BALL-33), physics transitions (EXP-BALL-32: teleports 1328→18),
  aerial bridge/ballistic cone (EXP-BALL-30/31) all landed 07-06/07.
- **Next:** v5 all-games scorecard (running); LOGO variance; adjudication gallery from union of
  our-loss windows; then plan Phase 6/7 — ball-state machine + viewport adapter + comparison video
  (needs AutoCam render on a held-out game for T4). B (Dahua joint retrain) + C (field_outline v3)
  now unblocked on the free GPU.

## 2026-07-06 afternoon — track-audit loop LIVE; aerial state promoted (EXP-BALL-30)

- Mark's near sets (441 labels) + track-audit adjudication (~280 labels, 3 games full) landed the same
  day they were built. Near delta from the first cycle: Iron best-config ALL .615 / N .500 / F .800;
  Spc near .322 → .444. Label→consolidate→rebuild→retrain loop is proven; v3 retrain running.
- **EXP-BALL-30:** audit says his labels are right and the track is wrong (~95% of disagreements =
  track faults, 40–60 m off); flagged "teleports" are AERIAL balls (out of vertical FOV, re-enter far
  upfield) that the tracker fumbles. **Aerial ball-state (plan §3b) promoted to the top tracker lever**;
  v0 = launch-cone "relaunch" transition, testable off cached dumps in the replay harness.
- Diverge sets P1–P8 live for all 8 dumped games (5 labeled so far). Viewport-first evaluation in place
  (track_continuity in every replay row); held-out fullgame dumps queued behind the marathon →
  viewport_compare (T3) next.

## 2026-07-06 morning — SELECTOR V2: far GO bar CLEARED on both held-out games (EXP-BALL-29)

- **Marathon 9/15** (Pittsford 06.01 in flight; ~4-5 h/game, completion ETA July 7 evening; server-side
  stall monitor `selector_marathon_monitor` ticking, 0 stalls). Supervision built for all 8 complete
  games: **25,813 frames / 942 gold / 333 none** (`sel_labels_*_full.json`).
- **Selector v2 trained at 8-game scale** (`kill_test_selector` now takes fullgame dirs; held-out guard
  refuses Spencerport 05.31 / Irondequoit 06.15 in training pairs). First run was poisoned by TWO
  train/eval feature mismatches — stride (cont_* per-step vs per-frame) and size_ratio (train lacks
  sizes, eval has them). Both fixed (`feed7d5`, stride-invariant meters-per-frame + per-feature
  knockouts) — see EXP-BALL-29.
- **Result: far argmax +0.18/+0.45 over raw on Spc/Iron — GO bar met on far, both games.** Score family
  = main carrier; geometry venue-overfit verdict reversed at 8-game scale. **NEAR is the open problem**
  (Spc near argmax .322 vs raw .467). Replay tracker (emission-only) hits Iron far .80 (> .845 bar is
  NOT met yet but close; Spc far .526).
- Next: near-band supervision/balance, per-game hand-tuned baseline rows on the same dumps,
  miss_costs + kickoff anchors in the replay, LOGO, 15-game retrain when the marathon lands.

## 2026-07-04 midday — CANDIDATE MARATHON LAUNCHED (decision: A then B)

- Mark: **A (full-game candidate marathon) → B (Dahua joint retrain)**; he labels top-down (set
  priorities live: P1=Iron-0615 set first; 90 cross-set duplicate frames auto-deduped by copying
  labels in; strips being regenerated as LOSSLESS PNG — JPEG 4:2:0 smeared small balls; PNG serve +
  builder default committed to MAIN 854f0a4 and deployed).
- **`selector_candidate_marathon` RUNNING** (task; waits for the PNG regen to free the decoder, then
  15 games, labeled-first order): `training/cli/dump_game_candidates.py` (fccde2e) — active-play
  stride-8 grid aligned 0-mod-8 (exact reference-model-grid intersection), resumable 1500-frame chunks →
  `G:allresearch\selectorullgame\<game_id>\{meta.json, part_*.pkl}`, detector = hn2 (frozen
  champion). **ETA ~5-10 h/game ⇒ 3-6 days; ntfy every 3 games + completion.** Consumers when done:
  static-distractor objects per game (+review galleries), selection-level supervision at scale
  (selector re-open conditions, EXP-BALL-24), hard negatives for B.
- **B (Dahua joint build) queues after the marathon.**

## 2026-07-04 morning — PHASE 0 CLOSED; hn series closed; labeling UX upgraded; static mining validated

- **Phase 0c decode migration FORMALLY VALIDATED (byte-exact):** streaming `build_human_crops`
  rebuild of Fairport 05.30 == production store 137/137 crops, worst mean-abs 0.000/255
  (`G:allresearch\selector\check_0c.log`). All four Phase-0 gates now PASS (0a byte-exact eval,
  0b rank diagnostic, 0c crop rebuild, 0d viewport alignment both layouts).
- **Candidate overlays LIVE on all 15 priority sets** (2,114 frames, 100% injected, API-verified) —
  Mark labeling with dots; one click/frame = listwise identity supervision.
- **EXP-BALL-28:** soft in-field prior ± airborne dome = no tracker effect (statics hurt RANKING,
  not the path). Arc-fit gravity feature slotted for the aerial ball-state phase.

- **Detector: `hm_reolink_hn2` is the champion; the warm-restart fine-tune lever is CLOSED**
  (EXP-BALL-25/26/27): hn1/hn2 "mining" never ran (index-format crash — fixed, 84d469d); their gains
  were +epochs; epochs have peaked (control degraded); TRUE mined round helped vs its control but
  8-ep and 2-ep variants both land under hn2. Mined crops (+2,391, vision-gated) stay in the store
  for the next FULL training run (Dahua joint build).
- **Labeling UX (Mark's asks):** (1) his single ball click (or not_visible) implies all other
  candidates negative — listwise; manual `D` = MOVING decoys only. (2) `inject_set_candidates`
  (d7cebbc) overlays OUR detector's top-K into set manifests' `context` (UI already renders dots;
  blue=top-5) — RUNNING over the 15 priority sets (task `selector_inject_sets`, ETA ~10:30).
  Labeling priorities for Mark: held-out Spencerport sets first (seg10/hard/seg3 + spc_hard_review +
  spc_tracker_uncertain1), then the 7 training-game `__hard` sets + heat_0527_c + heat_0615_lowconf.
- **Static-distractor mining (Mark's idea) VALIDATED** (`mine_static_distractors`, 9fdb7a1): on OUR
  held-out Spc dump — **13 label-confirmed static distractor objects, top one in 98% of frames**
  (1,717 dets) — a large share of the rank-11+ burial, confirmed by existing clicks alone. AutoCam's
  own det stream has ~none (its precision IS the selection gap, localized). Tiered output; static
  REAL balls are selector-negatives only (review crop per cluster).
- **NEXT BIG ARTIFACT — full-game candidate dumps for the 14 Reolink training games.** One marathon
  serves three consumers: static-distractor mining at scale, selection-level supervision at the
  volume the shelved selector bet requires (EXP-BALL-24 re-open conditions), and hard-negative
  sourcing for the Dahua-era full retrain. Cost estimate on the 1060: stride-8 active-play ≈ 12k
  inferences/game ≈ 5–10 h/game ⇒ **3–6 days marathon** (resumable, marathon-class like the
  detection marathon). Options: all 14, or start with 4–6 games (~2 days) to de-risk. Decision
  pending; Dahua joint build is the parallel/alternative GPU commitment.

## 2026-07-03 (later) — ball-selector iteration STARTED (branch `feat/ball-selector`)

Plan approved by Mark: **selection-level reference-label training** (dense selector supervision = reference model track
snapped onto OUR candidates, human labels as gold overlay) + listwise learned emission + person/play-
density head + ball-state machine + uncertainty-aware viewport; success bar unchanged (SELECTED far
>0.845 / near ≥0.978, then track continuity + viewport-divergence vs AutoCam). Branch
`feat/ball-selector` off `origin/feat/homegrown-ball-detector`, dedicated worktree
`../soccer-cam-ball-selector`, isolated server checkout `G:\ballresearch\selector\repo` (leave
`repo_hg` alone — other sessions may use it).

**Phase 0b DONE — RANK diagnostic + hn2 read-off (EXP-BALL-22):** the GT ball is in the candidates but
**rank 11+ of 24 ~40% of the time** (hard-mined GT); hn2 raised ceiling (Spc far 0.958) + near argmax
(0.467) and is still climbing → hn2 = new base detector, hard-neg round 3 justified; confidence-hybrid
flat at every threshold = saturated raw scores. Full numbers in EXPERIMENTS.md EXP-BALL-22.
Also fixed 3 stale unit tests on the branch (Reolink image-setting count, field_detect fake signature).

**Phase 0c decode migration COMMITTED (338bd91):** `build_heatmap_crops` + `mine_hard_negatives` now
stream label windows via `iter_frames_from_segments` (non-combined bases = one synthetic segment);
`build_human_crops`/`build_far_label_queue` switched dict → streaming. ruff + 1501 unit tests green.
STILL TO VERIFY server-side: rebuild one game's crops (Fairport) and compare vs the old store —
queued behind the 0a eval job (GPU/decode contention).

**Phase 0a PASS — BYTE-EXACT (2026-07-03 15:46).** Fresh `eval_detector --dump-cands` for BOTH
held-out games with `hm_reolink_human` reproduces the cached old-code dumps exactly: 1501/1501 frames
exact, 0 count mismatches, worst |dxy| 0.0000 px / |dscore| 0.00000 (`eval_validate_0a.log`,
`compare_dumps.py`). The refactored raw-segment eval is TRUSTED; also validates the segment-decode
path end-to-end on real 8K data (de-risks the 0c crop-builder refactor — its Fairport rebuild-compare
is still queued as the formal check).

**Phase 1 KILL-TEST HARNESS BUILT + CHAIN RUNNING (311f93b; task `selector_kill_chain`, no time
limit).** New: `world_model/selector_features.py` (14 context dims, knockout families),
`models/selector_net.py` (listwise softmax over K+1, pooled none-logit, temperature-calibrated, lazy
torch), `cli/build_selector_labels.py` (selection-level reference-label training: reference_model_track snapped onto OUR
candidate dumps, stability-filtered, gold ×20, active-play gated — plumbing-verified on real
Spencerport data: reference model 12,313 → 393 supervised dump frames), `cli/kill_test_selector.py`
(learned-argmax + rerank-emission replay + knockout sweep). Chain: dump Cleveland + Chili with
`hm_reolink_hn2` (~80 min each, measured) → build labels → kill test on held-out spc/iron hn2 dumps.
**Verdict in `G:\ballresearch\selector\kill_chain.log` ~19:15–19:45. GO = learned argmax ≥ +0.15 far
AND near vs 0.264/0.467 (hn2 raw argmax), both games.**

**Phase 0d viewport-loader audit — PASS on the untrimmed case (3/3):** vision-audited RNYFC
(`G:\ballresearch\selector\viewport_audit.py` → `vp_audit_rnyfc\*.jpg`): source-panorama crop at
`autocam_viewport.jsonl` (x,y) vs the `-once-processed.mp4` frame at the same global index — all 3
samples pose-exact (same instant), crosshair on the framed action. So (seg,f)→global mapping +
pan-center semantics are RIGHT for main-dir processed videos. **REMAINING:** the trimmed-basis case
(Reolink games whose AutoCam render sits in the upload subdir on a start-trimmed axis, e.g. held-out
Spencerport `bu14---...-05-31-2026.mp4` + `.jsonl`, `match_info.ini start_time_offset`) — audit after
0a frees the Spencerport segments. Do NOT trust Spencerport viewport math until that passes.

**Phase 2a DONE + DEPLOYED (7d5951f; annotation checkout 8984e3b, restarted, live-verified).**
LABEL-INVENTORY CORRECTION: the branch's far-label.html was stale — the DEPLOYED UI (PR #99, main)
already had `obscured` (click position) + a `not_game_ball` button. Actual D: data across 27 sets:
ball 2,676 · not_visible 469 · out_of_play 82 · **obscured 54** · not_game_ball **0** (null-coord
verdict, never used). 2a rebased onto the #99 UI and upgraded Distractor into a click mode that
stores **decoy coordinates** (`distractors: [[x,y],…]` on the frame's single row; orange ✕, several
per frame, no auto-advance; `action:"none"` rows still surface in F-nav). Server sanitizes the array;
`load_human_labels` ignores `obscured`/`none` rows by design (selector GT, not detector GT).
**Lesson re-learned: diff the DEPLOYED checkout before editing a tool that lives on another branch.**

**Phase 0d COMPLETE — both layouts PASS (EXP-BALL-23):** RNYFC main-dir 3/3 pose-exact; Spencerport
subdir render 3/3 at OFFSET 0 (sidecar already on the combined axis; the +1162 trim belongs only to
the YouTube upload the far-labels were made on). All T3 viewport math unblocked.

**v1 integration pre-built while the chain runs (770f38b, 2d77385):** `rerank`/`track_ball` accept
per-frame `miss_costs` (the learned `-log P(none)` hookup — near-excursion fix) and kickoff identity
`anchors={frame:(x,y)}` (in-radius candidates only, miss forbidden, bidirectional propagation;
unreachable anchor = no-op). Both unit-tested.

**KILL TEST RAN — NO-GO (EXP-BALL-24).** Learned selector at 2-game supervision fails the
pre-registered gate on Spencerport (argmax near −0.17 / far +0.03); Iron improved (+0.18 both) but
n=27. Knockouts: score family carries the signal; geometry features venue-overfit at this scale
(removing them HELPS far). Depth-percentile rescoring also tested → wash-to-negative (sweep_tracker
DEPTH-CAL rows). Two chain bugs found+fixed on the way: reference_model/dump stride-phase mismatch (reference model
now interpolates onto the ef grid) and a Windows drive-colon CLI separator.

**PIVOT EXECUTED per plan: B-track primary. `selector_hn3_chain` RUNNING** (launched 17:42): mine
round-3 hard negatives with hn2 (first live run of the segment-decode miner) → fine-tune
`hm_reolink_hn3` → dump both held-out games → sweep. **ETA ~01:30–03:00; results in
`G:\ballresearch\selector\sweep_hn3.log`; ntfy push on completion.** Success = held-out
score-argmax up + ceiling flat vs hn2 (far argmax 0.264 / near 0.467 / ceiling 0.958/0.989 are the
bars). Selector bet shelved until supervision scale materially improves (conditions in EXP-BALL-24
§Decisions; harness + miss_costs + anchors are ready when it does).

**Next after hn3:** read sweep → hn4 if still climbing, else venue-diversity labeling; 0c Fairport
crop-rebuild check (~30–40 min, idle box); C-track field_outline v3 retrain (automated) in the GPU
gaps; new-store label sets for Mark's obscured/decoy labeling continue to accumulate value.

## 2026-07-03 — SELECTION is the bottleneck, not detection (start here on resume)

Full write-up (with the held-out numbers + external comparison, kept out of the repo per policy):
`F:\archive\OnceAutocam\ball_tracking_findings_2026-07-03.md`. Repo-side takeaways:

- **The detector is not the problem; selecting the game ball is.** Held-out candidate CEILING (ball in
  the detector's peaks) is far ~0.91 / near ~1.00 — already at/above the target bar. But the tracker's
  SELECTED pick is only far ~0.61 / near ~0.54. The ball is in the candidate set; the tracker latches a
  distractor. **Always decompose eval into ceiling vs selected** — a single R15m number hides this.
- **It's a precision/confidence problem, not recall.** score-argmax (top-scored peak = GT ball) is only
  **0.24 far / 0.30 near**: the game ball is rarely the highest-scored candidate. Recall (ceiling) stays
  high; confidence tails off as the ball gets far/faint, so distractors outrank it and Kalman keeps the
  wrong lock. Fix = distractor suppression / distance-calibrated confidence, not more recall.
- **The human far-labels are SELECTOR/tracker GT, not detector data.** `ball` xy = track anchor on hard
  frames; `obscured` = where the game ball is while invisible (the detector *cannot* see it — only a
  selector can carry the track through occlusion); `not_game_ball` = identity/distractor supervision.
  This session mistakenly trained them into the detector (as crops) → no held-out gain, as expected.
  Real target = **find THE game ball as ONE continuous track** (identity + continuity through occlusion),
  measured by track length/continuity — not per-frame hit rate. → **task #17 (world-model/selector).**
- **Raw-segment decode infra landed** (`data_prep/segment_decode.py`; see EXP-BALL-21 / DECISIONS
  2026-07-02). Wired into `build_far_label_queue`, `build_human_crops`, `eval_detector`. STILL TODO:
  `heatmap_dataset.build_heatmap_crops` + `mine_hard_negatives`; validate refactored `eval_detector`
  against the old-code candidate dump; switch the two queue/crop builders from dict → streaming.

## reference-label training → homegrown ball detector (2026-06-30)

**Goal (Mark):** train OUR ball *detector* (HeatmapNet, not a viewport model) so that OUR existing
tracker (`world_model.reranker.track_ball`), fed our detector's detections, follows the ball to
viewport tolerance (~10–15 m) everywhere — **matching AutoCam in normal play and beating it on far
balls vs our human GT.** Pipeline at inference: `detector → existing tracker → viewport`.

**Key finding that reframed everything (EXP-BALL-16, GT-grounded).** On 1,880 human far-GT balls
(the frames AutoCam loses): the ball is in AutoCam's re-run detections **0.97** of the time, the
existing tracker over those detections lands within **R15 m 0.77** (median 2.1 m) of GT, while
AutoCam's own **viewport is 0.15** (median 41 m). AutoCam's raw viewport-gated pick only realizes
0.10. So **detection is fine, selection is the game** — and the existing tracker already solves it.
The viewport-GT offset is random-direction (not a coord bug): AutoCam genuinely looks elsewhere.
→ **Reference model = the existing tracker over AutoCam detections + human-GT override**, not the viewport.

**Reference model pipeline (`data_prep/reference_label_dataset.py:reference_model_track`).** Per frame: build Candidate lists
(human `ball` overrides; `not_visible`→empty; else AutoCam `autocam_detections.jsonl` above conf) →
`track_ball` → snap each smoothed position to the **nearest in-field detection** (the real ball
pixel; drop if unbacked/off-field) → keep. Restricted to **active play** (game_state first/second
half — warm-up/halftime AutoCam tracks players) and **in-field** (marathon detections have off-field
FPs). Human far-GT is exempt and always kept. All three reference model bugs (warm-up, off-field, Dahua
noise) were caught by the **crop vision-gate before any training** — always eyeball crops first.

**Build (`cli/build_reference_label_dataset.py`).** reference_model_track → `build_heatmap_crops` with **NVDEC
hardware decode** (`heatmap_dataset.build_heatmap_crops(hwaccel=True)`; the box is 4-core so CPU
decode was the wall — Reolink HEVC 7680×2160 decodes 102 vs 31 fps). Note: decode is still
full-video-per-game (GOP 20–50, no cheap seek), ~hours for many games. `--max-per-game` caps crops
for storage. `--camera reolink` for the clean first build (Dahua 2024 games have noisy AutoCam
detection + no GT to anchor — Reolink-primary; add Dahua down-weighted later).

**Held-out eval (`cli/eval_detector.py`, validated end-to-end).** our detector over the held-out
game's band (NVDEC, tiled to fit the 1060) → `extract_peaks` → inverse-warp to source → `track_ball`
→ meters vs human GT (R5/10/15), far/near by apparent size, vs the AutoCam-viewport bar. Held-out =
`heat__2026.05.31_vs_Spencerport_gold_2_away` (545 GT balls, frames 6714–21760).

**Build DONE, training RUNNING on DESKTOP-5L867J8 (2026-07-01).** Reolink build finished:
`G:\ballresearch\reference-label\crops_reolink` = **76,875 crops** (71,332 train / 5,543 Cleveland-val /
45,164 positive) from **15 Reolink games** (holdout Spencerport, val Cleveland). Training HeatmapNet
base24 40ep → `runs/hm_reolink/best.pt`, GPU-bound ~23 min/epoch. **Held-in Cleveland val recall
peaked 0.387 @ epoch 5** then flat (0.38x) — clears the ≫0.16 sanity gate; a plateau is forming.
Orchestrated by **two scheduled tasks** (survive a session close — a `Start-Process` launched inside
a WinRM session does NOT): `reference_label_chain_reolink` (build→train→auto-eval) + `reference_label_watch_reolink`
(early-stops training at a val-recall plateau — no new best for 6 epochs, ≥12 — which drops the chain
through to the eval). Logs are **UTF-16BE** (`Get-Content -Encoding BigEndianUnicode`); heartbeats
`chain_reolink.status` / `watch_reolink.status`. Box worktree `G:\ballresearch\reference-label\repo_hg`
(HEAD 7e10727 for build/train; `eval_detector.py` alone bumped to 0155dc4). venv `G:\v4bench\wt\.venv`.
Branch `feat/homegrown-ball-detector`. (One stale eval-waiter from the original overnight run had to
be killed — it fired an early eval on the epoch-5 ckpt and was contending for VRAM.)

**Success bar (Mark, restated 2026-07-01):** OUR `detector→tracker` must **match AutoCam on
near+medium balls and beat it on far**. `cli/eval_detector.py` now prints this head-to-head directly:
ALL / NEAR+MED / FAR bands, each with OUR detector→tracker vs **AutoCam viewport**, plus two
diagnostics — **AutoCam-detections→OUR-tracker** (isolates whether a far gap is our *detector* or our
*selection*) and our per-frame candidate ceiling.

**RESULT (2026-07-01) — goal NOT met; clear diagnosis (EXP-BALL-16 for the table).** Held-out
Spencerport: OUR detector→tracker R15m **0.24** (median 51 m) — does NOT follow the ball. The
AutoCam-viewport baseline is **broken** (R15m 0.026, median 57 m — not a credible product number →
viewport loader misaligned; the old "AutoCam 0.15 far bar" is discredited too). Viewport-independent
truth: our detector SEES the ball (ceiling **0.95**), our tracker WORKS (AutoCam dets→our tracker
**0.85**), but the join (our detector→our tracker) is **0.24** → the gap is **SELECTION**: our top-k=24
peaks bury the ball in confident distractors and the Viterbi tracker locks onto the wrong trajectory
(NEAR 0.067 is worse than FAR 0.288 — not following the ball at all).

**OVERNIGHT PDCA 2026-07-01→02 (EXP-BALL-17..20). Tooling: `cli/eval_detector --dump-cands` →
`cli/sweep_tracker` replays the tracker under many configs in SECONDS off a cached candidate dump — this
broke the 40-min-per-hypothesis loop and is how all of the below was found.**

**Wins (validated on TWO held-out games, Spencerport + Irondequoit):**
1. **Teleport gate was the far bug.** The tight meters-space gate hard-excluded the true far candidate
   (meters ill-conditioned near the far touchline). Loosening it lifts **far R15m 0.288 → ~0.65**, median
   **51 → 12 m**, and the tracker finally beats score-argmax. Cross-validated (Iron far 0.455 → 0.727).
2. **Corrected an overfit:** the single-game optimum (a0.3/mj40/v20) was Spencerport-tuned; robust default
   is **a1.0/mj25/v12** (α raised because the hard-neg detector's scores are now worth trusting).
3. **Hard-neg fine-tune** cleaned candidates + lifted near *detection* (argmax 0.244 → 0.378); recall/
   ceiling held. Detector generalizes (Iron ceiling 0.91–0.94).
4. **Fixed the BAR:** AutoCam's viewport/sidecar is camera *framing* (~53 m from ball), NOT detection —
   the "AutoCam 0.15 far" premise is dead. Real bar = AutoCam-dets→tracker (far **0.845**/near **0.978**);
   our ceiling (0.933/1.0) exceeds it, so the goal is achievable via selection/score.

**Scorecard vs goal** (far>0.845, near≥0.978): FAR **~0.55–0.73** cross-validated (was 0.288 — big,
tractable, candidate-quality-limited). NEAR **~0.19–0.31** (was 0.067) — the OPEN problem.

**Near is DETECTOR-quality-limited (diagnosed, EXP-BALL-19/20):** the ball is in candidates 94–99%
(ceiling), but the detector scores a distractor above the near ball ~60% of the time (argmax near only
0.38 Spc / 0.06 Iron), and the confidence-hybrid can't rescue it (raw sigmoid is saturated ~1.0). The two
tracker levers are exhausted (teleport fixed, cross-validated). **So the remaining gap on BOTH far and
near is DETECTOR candidate quality, not the tracker.**

**Validated architecture / next levers:** (a) **detector** — the biggest lever now: near-focused training
(size-adaptive heatmap targets so big near balls score high; near-distractor hard-negs) and the
**high-value labels Mark offered** (far balls, distractor-disambiguation, new venues — never normal play);
(b) **selector** — a mode-aware / per-frame-competitive path (the RESEARCH_REPORT world-model) for the
near far↔near excursions the single global-smooth Viterbi can't follow. Running overnight: 2nd hard-neg
round (`reference_label_hn2`, both-game sweep). Detector artifact now = `runs/hm_reolink_hn/best.pt`.

## Game-phase detection — untrimmed-KO opt-in localize + PRODUCTION-SAFE (2026-06-30, latest)

Committed on `feat/phase-detection-game-start`: `3923ad5` (detector) + `bae8a1f` (S1 guard docs);
NOT pushed. See EXPERIMENTS.md **EXP-PHASE-14** and `~/.claude/plans/untrimmed-ko-handoff.md` (final
state) for the full write-up.

**Trimmed reolink 54/63 (86%) — up from 53/63 (EXP-PHASE-15, 2026-07-01):** halftime anchor is now
Mark's "whistle just before the field-empty; else the decline onset", with **central** dip selection
(a first-half stoppage can be the longest empty) and KO **decoupled** from the output HT (`ht_ko`).
HT 14→15/18 (W.Seneca +163→−2s), KO 13/15 unchanged, 2H 14/18, END 12/12; fixtures byte-identical.
Default `PHASE_HT_MODE=dipfirst` (revert with `=committed`). The opt-in-localize structure stands:
`fuse_phases(..., localize=False)` default (trimmed CLI + fixtures never localize); `detect_phases`
passes `localize=True`.

**Combined-video (untrimmed = production regime) KO: 9/14 within-10s** (ff04e6d was 8/13). Fix =
full-field BAND anchor `[0.55,1.8]×busy` + not-cleared (the UPPER bound rejects dense warm-up crowds
that over-localized before). 05.31-Spencerport −83→−1s (removed a confident-wrong trim).

**Auto-trim gate = `ko_trustworthy`, backup = 60s (decision 2026-07-01).** Trim =
`KO − PHASE_KO_TRIM_BACKUP_SECONDS` (60s; decoupled from the NTFY walk's 240s), so an EARLY KO is
trim-safe; only a LATE KO mis-trims. Every trusted, **non-truncated** KO is early/tiny (worst −42s,
< 60s margin). Gating on `ko_trustworthy` (not `ok`) auto-trims 9/14 combined GT games (was 7), all
within 60s. **Truncated-start is NOT separable** from a real game by any available signal (no reliable
schedule; field-dip / block-onset / asym all overlap — 05.27 real ≡ 05.09 truncated), and the
`truncated_start` flag does not exist in the live pipeline. Per **option B (accepted)** we auto-proceed
on trust and let a truncated recording (05.09, 06.06-Fairport) silently mis-trim rarely, caught by the
S3 verify loop / a viewer — rather than interrupt every confident game. The old "S1 skips on
`truncated_start`" guard (decision 8) was never implemented and is not achievable; superseded here.

**Ceiling reached** for the audio+player-curve signal set (9/14 vs 84% trimmed). Reverted failed
levers (curve-onset, loosened-clear bench-dip, ball-refine, symmetric-trust) — all in EXP-PHASE-14.
The 5 combined misses are genuinely signal-limited; 3 correctly untrusted (→NTFY), 2 early/trim-safe.

**DECISION (Mark) — RESOLVED 2026-07-02:** flip the game-start default TO phase-detection. Shipped on `main`
(`game_start_method = phase_detection`, commit `e6a342d`): Reolink-first, Dahua→NTFY fallback, `ko_trustworthy`
gate, 60s trim backup. Accepted the 64% display accuracy + human-verify (safety bar met; the gap is display-quality,
caught by the S3 verify loop, not trim-safety). See cross-repo plan `~/.claude/plans/idempotent-sniffing-blanket.md`
§10 (decision) + §14 (verification, 131 tests green). Post-trim display continues to use phases regardless.

## Game-phase detection — kickoff signature + GT review (2026-06-30, earlier)

Interactive GT review (Mark verifying each off-boundary on YouTube) + two detector passes.

**GT corrections found + written to game.json (source=human):** 06.06 Fairport KO was invalid
(mapped before video start) → start-truncated; 06.10 HT 42:23→**44:25** (the 42:23 was the ref's
attention-whistle; the detector's 44:23 was right); West Seneca END → end-truncated. Truncation now
has explicit `truncated_start`/`truncated_end` booleans (see DECISIONS 2026-06-30); `trunc_flag.py`
is in the repo; phase_eval scores truncated games **per-boundary** (valid boundaries still count).

**Detector — signature-driven kickoff (commits 5026ec5, 6461a53):** KO/2H now = a CENTER static-
ball restart + a kickoff whistle (tight to the ball, or part of the 2H "ready" multi, or no-whistle
for wind-masked) + a near-full field (relative count) — applied throughout the video. Fixed the
"grabbed a one-team restart / a positioning whistle / a later restart" misses.

**Reolink within-10s (verified):** KO **12/15**, HT 12/18, 2H **10/18** (was 5), END 10/12, ALL
**44/63 (70%)**, **median 1.6s**. Near-exact now: 05.07, 06.04, 05.10, 05.30-Western, 05.31-gold,
06.06-Fairport, 06.10; KO fixed on West Seneca/05.27/05.28/06.06-S.

**Remaining reolink misses (next):** (1) HT-selection family — 05.27 +139, 05.28 +194, West Seneca
+163 (GT correct; detector grabs the wrong halftime multi). (2) Two regressions the kickoff pass
introduced: **06.01 2H** -193→+379 and **06.08** (long 115-min game, now rejected: 2H -191 / END
-1655). (3) Truncated hard games 06.07-BU15, 03.21. Dahua KO/2H still need the homegrown ball
detector. NOTE: 70% isn't comparable to the earlier 60% — per-boundary truncation grew the
denominator (44→63); the within-10s count rose in every transition.

## Game-phase detection — FULL coverage of all GT games (2026-06-30)

**Coverage achieved.** The detector now scores **every** human-GT game, not just reolink (was ~13
of 38). The reolink-only filter is gone (`--reolink-only` is now opt-in); the dahua paths that
already existed are now actually exercised:
- **video**: `find_fullframe_video` picks the largest non-segment, non-cropped mp4 (dahua
  `combined_video` is frequently missing/odd across the 2024 archive).
- **orientation is auto-detected**, NOT from `video_rotation` (which is inconsistent — raw files
  tagged rot=0, rotated files too). `player_curve` votes in-field persons both ways over the first
  frames; `ball_restarts` flips iff that lands more detections in the upright polygon. **Vision-
  verified** on raw + pre-rotated dahua games (players land in the field; dahua 06.15 HT frame =
  field empty + teams at the sidelines).
- **no-play-plateau robustness**: youth games whose field never empties at halftime used to hard-
  fail; `segment()` now returns a placeholder and fusion uses the central multi-whistle (the
  earlier of the symmetric HT/2H pair) for HT. Fixed 3 reolink games (05.07 perfect).
- **no-audio crash fix** (some dahua combined videos have no audio stream).
- **misalignment guard**: games whose video span (`voff+vdur`) differs from the GT recording span
  by >120 s are incomplete or multi-game videos (06.01 -20 min, 10.13 +76 min); their timeline
  can't map to GT, so they're excluded as a DATA issue (like truncated games).

**Honest within-10s vs human GT (33 aligned games, 5 dahua excluded as data issues):**
| split | games | within-10s | median |err| |
|---|---|---|---|
| **combined** | 33 | **33%** (43/132) | 49 s |
| **reolink** | 13 | **60%** (31/52) | **3 s** |
| **dahua** | 20 | **15%** (12/80) | 128 s |

- Reolink is strong and **up from the prior reolink-heavy "48%"** (no-play robustness + symmetric
  HT/2H pairs). Near-perfect: Upper_90 (all <3 s), 06.04 Irondequoit (all <4 s), 05.07, 05.30.
- Dahua: **HT/END decent** (player-curve dip + order; 06.15 HT -1 s, 09.21 HT -9 s, 07.02 2H -11 s)
  but **KO/2H poor** — no usable whistle (8-16 kHz audio) so KO/2H lean on AutoCam ball restarts,
  and the center-circle restart is often mis-clustered (picks a goal-area restart, not the centre).

**Real remaining detector gaps (not data):**
- Dahua KO/2H. **Measured (2026-06-30) and ruled out the easy fix:** the player-curve `on2`
  (field-refill at the end of the HT dip) is a LOWER BOUND on 2H, not the kickoff — it ≈ GT 2H only
  when the 2nd-half warm-up is short (05.01 on2 51:08 vs GT 50:56, where the ball restart wrongly
  picked 60:09), but it REGRESSES games where the ball restart is already right (07.02 ball 47:07 =
  GT 47:18, on2 39:50 would be -448 s). `on1` ≈ 0:02 always (warm-up onset), useless for KO. There
  is no clean `on2`-vs-ball selection rule (distance-from-on2 doesn't separate the two regimes). The
  true gap is the dahua ball **detection**: the actual 2H-kickoff center restart is often not
  detected (AutoCam center cluster lands on a goal-area restart), so KO (symmetric off 2H) follows
  it wrong. Needs better center-restart detection (homegrown ball detector), not selection.
- A few reolink 2H -60..-120 s (05.27/05.28/06.01) and KO outliers (West_Seneca +384, 06.06 +236).

Branch `feat/game-phase-detection` pushed to origin. Box scripts (`G:\ballresearch\phase_*.py`)
mirror the committed copies; per-game signal cache rebuilt for all dahua games with correct
orientation. `phase_eval.py --human-only` is the scoreboard; `--include-misaligned` re-adds the 5.

## Game-phase detection — split to its own branch (2026-06-29)

Phase-prediction work now lives on **`feat/game-phase-detection`** (off `main`), extracted from
the `feat/homegrown-ball-detector` mega-branch so it can iterate/merge independently. Code:
`training/data_prep/phase_detect.py` (multi-signal detector: player-on-field curve + AutoCam
ball-restart + whistle), `phase_eval.py` (scores `--predict` output vs `game_state` source=`human`,
per-boundary seconds + within-10s fraction), `static/phase-edit{,-yt}.html` (GT verifiers — their
`/api/phasesv2` + YT-match endpoints still live on the mega-branch's `annotation_server.py`; port
if the in-browser editor is needed here). Detector/eval run on the box against `G:/F:`.

**Latest eval vs human GT (2026-06-29, 12 games / 48 transitions, predictions from 6/28):**
- within-10s **14/48 (29%)**, median |err| **72.5 s**; per-boundary medians: kickoff 42.8 s,
  halftime 17.7 s, second_half 125.4 s, end 133.6 s.
- **Bimodal**, not uniformly weak: 6/04 Irondequoit is exact on all four (kick +0 / half -4 / 2H +5 /
  end +0); 6/01 Pittsford + 6/06 close-ish. But several are off by **tens of minutes**
  (6/10 Lakefront: 2H -1699 s, end -3152 s; Upper_90: kick +356 s, end -705 s) — and some of those
  are even flagged `OK` by the detector's own cross-check, so the self-assessment is unreliable too.

**Alignment hypothesis DISPROVEN (verified).** The outliers were NOT a trim/segment offset (errors
weren't a constant per-game shift). Three real causes, all addressed or scoped:
- `ball_restarts` **crashed** on dahua sidecars (`KeyError: 't'` from the once-native `.mp4.jsonl`);
  fixed to read `ball_track.jsonl` {seg,f,x,y}->global sec. 6/10 video is **NOT missing** (full 97
  min present); it failed purely in fusion.
- **Fusion** leaned on the player-dip for halftime and capped END at `ht+sh`, so a spurious early
  dip (6/10 @21 min) killed the real end-whistle (which WAS detected @94.9 min).
- **Whistle detector is wind-noisy** (6/10: 17 multi-blasts; real HT/END are in there but buried).
  Per-frame wind-vs-whistle cleanup doesn't separate cleanly (kills clean games' real whistles), so
  we lean on **fusion + boundary signatures** instead of perfect whistle cleanup.

**Signature-based fusion (Mark's spec, 2026-06-29):** KO=single whistle->center ball-restart;
HT=multi-whistle the player-dip FOLLOWS (pick the one nearest game-centre); 2H=single whistle->next
center restart; END=last late multi-whistle (no `ht+sh` cap). Result on the 13 scored human-GT
games: **within-10s 27%->38%**, END **median 134s->2s** (8/13), HT **median 18s->6s** (7/13),
6/10 now 2H -3s / END -1s.

**GT is CORRECT — do NOT re-investigate a "+60s GT offset" (2026-06-29).** A timestamp spot-check
appeared to show human GT ~60s late on several games; this was a SCRIPT error, not a GT/web-app bug.
The YouTube uploads are the TRIMMED videos (yt_dur ≈ trimmed dur, confirmed via yt-dlp), so YT time
= global − trim_offset. A one-off check script used `t = global` instead of `global − trim_offset`,
so its links pointed ~trim_offset late; Mark's reported YT times + trim_offset exactly match the
stored game_state. The phase-edit-yt editor (offset = match_info trim_offset) is correct. Net: the
eval numbers below are scored against CORRECT GT; the detector's KO/2H/HT misses are real.

**KO snap tighten (2026-06-29):** within-10s 44%→**48%**, KO 4→6/13 (median 13s) — symmetric KO
prior snaps to a restart only within ±60s, else trusts the prior (6/10 +102→+24s, 06.01 −54→0s,
GUFC +106→−4s). Real remaining detector misses (vs correct GT): 06.01 2H −3min (grabs a warm-up-
return touch, not the real 2H set→burst), 05.27/05.28 HT +3min (HT locks onto a wrong dip/multi).

**KO/2H precision pass (2026-06-29):** got to within-10s **44%** via the phase ORDER + structure
(Mark's insight), after several from-scratch-selection approaches all washed out.
- DEAD ENDS (tried + reverted, each regressed as many games as it fixed because KO/2H are limited
  by the ball-restart CANDIDATES, not selection): whistle-gated restart (drops the real kickoff
  when its whistle is wind-masked: 6/04 +0->+238s), whistle->restart pairing, motion-confirm
  (set->burst burst is real — validated — but "first confirmed" lands on the wrong restart: 6/10
  +1352s), frame-scaled center tolerance (too tight on 1080p trims). The motion `cen_motion` data
  is cached in phase_cache but NOT used by the fusion.
- WHAT WORKED (committed): use the reliable HT (median 6s) + END (median 2s) to CONSTRAIN KO/2H.
  **2H = first center restart in [HT+3min, HT+18min]** (ordered after halftime, plausible break) —
  fixed Upper_90 2H -453s->-1s. **KO = equal-halves symmetric prior HT-(END-2H), snapped to the
  nearest real restart before HT** (rejects warm-up), first-whistle fallback for no-ball games.
  Result: KO 2->4/13, 2H 3->4/13; **Upper_90 + 6/04 now solved on all four boundaries**; no
  regressions. Remaining KO/2H misses (~1-3 min) are candidate quality: dahua 8kHz (no whistle,
  e.g. 09.30) and games where the ball detector missed the kickoff restart. Next gain would need a
  better ball-restart detector or a supervised whistle model, not more fusion.

**Still only 13 of 43 GT games scored** — 26 lack predictions: ~23 are 2024/25 **dahua_segments**
games whose video IS present (top-level timestamped `.mp4` + `combined.mp4`) but `files_offsets`
only looks for subdir/​combined mp4, and the detector's default list is **reolink-only** (line
~339). Extending coverage to dahua = next after KO/2H.

**COVERAGE is the bigger problem (census 2026-06-29).** Mark labeled **43** games with human GT,
but `phase_eval` scored only **12**. The other 31: **6 truncated** (excluded by design) + **25 with
no prediction**. Running `phase_detect --predict` on the 25 reveals THREE failure modes, not one:
- **no video on F:** — several 2024 flash games (`no video file in F:\Flash_2013s\...`); only the GT
  timestamps were entered, the source video was never archived. Data gap, not a detector issue.
- **detector abstains** — `no-play-plateau` (e.g. 6/06 Fairport, a 1080p video): the player-on-field
  curve never formed a clear plateau, so the detector correctly declines rather than guessing.
- **`KeyError: 't'` CRASH (bug)** — `phase_detect.py:300` `T.append(r["t"])` assumes every AutoCam
  sidecar line has a `t` key; some games' `.mp4.jsonl` use a different schema, so the ball-restart
  parser crashes (flash 09.30, 10.04 — ~3 min in, after the curve). Real fix needed: tolerate
  missing `t` (derive from `f`/frame index, or skip the line).

**Prioritized next steps:** (1) fix the `KeyError:'t'` parser bug → unblocks video-having games;
(2) confirm + fix the alignment/offset outliers (6/10, Upper_90) → could lift several into <10s;
(3) scope decision on the no-video 2024-flash games (need source video archived first).
Full per-game census: `G:\ballresearch\predict_missing.summary.json` (batch running).

## Game-phase detection — multi-signal, half-length agnostic (2026-06-28)

`training/data_prep/phase_detect.py` — fuses **player-on-field curve** (yolo26n persons in the field
polygon; halftime = field empties) + **ball restart** (AutoCam `<video>.mp4.jsonl`: ball static at
center circle then moves = kickoff → precise KO/2H) + **whistle multi-blast** (HT/END). Picks the
most precise signal per boundary, cross-checks by relative timing; half-length range is only a
sanity gate (no fixed-40 assumption — handles weekday-league 40min, weekend-tournament/youth
30-38min, indoor dome). Per-game compute cached (`phase_cache/<gid>.json`, ~2min/game then instant).
Sanity gate rejects implausible fits — never writes garbage.

- **Validated 6/04 (frame GT): KO 2:37.02 (±0.02s, ball), HT 42:34, 2H 50:21, END 90:09** — all <10s.
- **Reolink coverage: 12/24 game_state.** 6 whistle-40 (EXP-PHASE-02) + 3 manual play_windows + **3
  new fused & vision-verified: heat 5/28 (40min), heat 6/06 Sullivan (36min), flash 3/21 (34min,
  indoor dome).**
- **Known gap — halftime warm-up on field:** when teams warm up on the pitch during halftime, the
  player dip is short and the ball 2H can latch a warm-up center-kick → rejected (5/31_14.40, 6/07
  Lakefront) or asymmetric (5/30 Fairport, 6/08 football-field). Fix = require KO/2H corroboration
  across ball+player-formation+whistle (relative timing), pending. no-dip games (5/30 WNYF, 6/06
  Fairport, 6/07 BU15) need halftime from the ball's idle gap. Aborted false-starts + 2025 raw-only
  games are not real gaps. Details in EXPERIMENTS.md EXP-PHASE-03.
- **Next:** corroboration refinement for warm-up/no-dip games; then pipeline integration (training
  game_state annotation; optional production auto game-start to assist the NTFY prompt).

## IMPLEMENTATION ROADMAP — JSONL measurement store (approved 2026-06-26, autonomous build)

Design locked in DECISIONS.md (3 entries: store-next-to-video / split-preprocessing / frame-indexing+corruption).
Mark: "start with implementation … just run this marathon until it completes." Marathon is NOT relaunched again —
it finishes writing its current correct-geometry `detections.json`; we **convert** to the new format post-hoc.

### PROGRESS (2026-06-26)
- **Step 1 (`game.json` builder) — DONE across all 103 games.** Tool: box-scratch `G:\ballresearch\measurement_store.py`
  (server paths + manifest.db internals → NOT in OSS repo). Wrote game.json next to each video on F:: `segments[]`
  with demux-canonical `frames`+`global_offset`+`corrupt[]`, `field_polygon` (**65 games**, rescued from manifest.db
  `field_boundary` → v4_fields/gamedata fallback), `game_state` phases (**27 games**, manifest.db human rows, contiguity-
  enforced). seg basis = registry `segments` on disk, else `resolve_source()` (the marathon's resolver, `:combined` for
  the 5 tournament umbrellas). **Trainable coverage: 73 → 60 polygon, 27 human phases.**
- **Registry curation metadata now in game.json** (backfilled all 103 + builder updated): `name`, `orientation`
  (**12 upside_down**, 91 right-side-up), **`needs_flip`** (**2 True**: `flash__2025.05.17_vs_NY_Rush_away`,
  `heat__2025.06.02_vs_Fairport_home`), `game_type`, `trainable`, `exclude`/`exclude_reason`, `video_source`.
  **FLIP CORRECTNESS FLAG:** both needs_flip=True games are trainable AND have `combined_video=None` -> the marathon
  resolves their UPSIDE-DOWN raw and would emit upside-down detections. Decide before the marathon reaches them (at
  ~8/72 on 2024 games; these are 2025): flip-before-detect vs accept-and-flip-downstream.
  - **RESOLVED 2026-06-26 (vision):** both `needs_flip` games are ALREADY right-side-up in their mp4 (flip **baked into
    pixels**, no tag) — Mark confirmed; flipping would invert them. `orientation` is raw-camera provenance only.
    **Replaced needs_flip with `video_rotation`** in game.json (resolved video's display tag: **8 games `-180`**
    tag-corrected, **95 `0`**). cv2 auto-applies it; PyAV ignores it. **FIXED:** `warped_dataset.apply_display_rotation`
    + `resolve_video_rotation` (explicit → game.json-beside-video → 0); both crop builders (`heatmap_dataset`,
    `warped_dataset`) apply `cv2.flip(img,-1)` per frame when `video_rotation==±180`. Self-sufficient (reads game.json,
    no assembler dependency). Unit-tested (`tests/test_video_rotation.py`), ruff+pytest green. So the 8 tag-corrected
    games no longer train upside-down.
- **Promoted `heat__2026.06.15_vs_Irondequoit_away` to trainable (2026-06-27)** — was `trainable=False` only because
  `has_labels=False` (set before we consolidated its 301 human far-labels). Now `trainable=True`+`has_labels=True` in
  registry (backup `.bak_promote_irondequoit`) + game.json. **Trainable = 74.** NOT in the running marathon's work-list
  (fixed at launch=72) → **must be processed in the post-marathon all-games detection pass** (#27) along with the
  non-trainable completeness games. Its labels are already in `ball_labels.jsonl` (heat_0615 sets, +1181 offset).
- **Marathon PREFETCH speedup (2026-06-27).** Added `--prefetch` to `gen_detections_all.py`: a producer thread does the
  `grab()`/`retrieve()` decode into a bounded queue while the consumer runs DML `detect()` — overlapping CPU decode with
  GPU inference (both release the GIL during their C work). **Verified byte-identical detections** vs serial (CPU 300 +
  DML 500 frames, 0 diffs) AND refactored-serial == old-serial (0 diffs, so resume is safe). **DML A/B (uncontended):
  7.25 → 8.54 infps = ~18% faster on Dahua** (Reolink should gain more, being decode-bound). Deployed + relaunched
  (resumes from `.done`=17; `--prefetch` forwarded to workers via run_parent; `run_marathon.cmd` updated). Backup
  `.bak_preprefetch`. **Revised ETA ~2.1 days** (from 2.5). Memory note: bounded queue (maxsize=4) ~200MB on Reolink.
- **dav_only → mp4 conversion — DONE (8 games, 30 segs, 0 fail).** `G:\ballresearch\dav_convert.py`: lossless remux
  (`-c:v copy -c:a copy`, AAC audio **byte-identical** to source — MD5-verified), in place on F: as `<dav-stem>.mp4`
  (matches the registry segment stems). Now resolvable + offset-tabled; the running marathon will pick them up when it
  reaches them (they're later in its queue).
- **Known residual gaps (for the final audit, not blockers):** 13 trainable games lack a field polygon; 46 lack human
  phases (some are in `play_windows.json` — builder doesn't pull that yet); `heat__2025.07.22_vs_Fairport_away` has 1
  corrupt segment (demux→None, flagged).
- **Step 2 (`ball_labels.jsonl` consolidator) — DONE (2,438 labels, 7 games, vision-verified).** `G:\ballresearch\build_ball_labels.py`.
  Per-game `ball_labels.jsonl` next to video on F: (`{seg,f,a,p,src,set,ts}`, off transient D:). Game-match: dir → date+opponent
  (handles `guzzetta`==heat, `D:\soccer-cam-storage` clips). **Combined-basis recovery:** spc_*/heat_0615 sets were labeled on
  **start-TRIMMED raws** (Spencerport raw 80640 vs the marathon's full `combined.mp4` 81800), so frame_idx needed a constant
  offset. Auto-computed per game by **frame-matching the raw against the combined** (downscaled diff≈0): **Spencerport +1162,
  Irondequoit +1181** (each its own start-trim, no drift). Vision-verified BOTH recovered: markers land squarely on the ball.
  Per game: Cleveland 274, Pittsford 336, Chili 372, Spencerport 633, Fairport 180, Lakefront 342, Irondequoit 301.
  **2 sets still unmatched** (Pittsford `__queue` 60 — date-only clip; re-indexed `irondequoit` test clip 177). The vision HARD
  GATE caught the misalignment before shipping bad labels — see [[feedback_verify_label_semantics_with_vision]].
  NEXT: fix Pittsford `__queue` match (`18.28` token); `play_windows.json` phase fallback; viewport/detections/track converters → full audit.
- **Steps 3–5 (viewport/detections/track converters) — DONE + validated (2026-06-27).** Tool: box-scratch
  `G:\ballresearch\build_sidecars.py` (idempotent, mtime-gated, `--require-done` so only marathon-complete detections
  convert; writes sidecars + `README.measurements.md` provenance next to each video on F:). **Format follows the locked
  DECISIONS.md table** (flat fields), NOT the older `{seg,f,v}`/`{seg,f,d}` sketch in the build-order list below:
  `autocam_viewport.jsonl {seg,f,x,y}` (camera center), `autocam_detections.jsonl {seg,f,x,y,conf}` **one row per
  candidate**, `ball_track.jsonl {seg,f,x,y}` (gamedata `track.jsonl` was already this shape). Global→(seg,f) via
  `game.json segments[].global_offset` (viewport keys 1-based → `g0=k-1`; detections keys 0-based global → `g0=k`).
  **Coverage: viewport 55, detections 28 (= marathon-`.done`; tail auto-finalizes as the marathon completes — re-run is
  idempotent), ball_track 27; READMEs 69.** Validated on `flash__2024.05.01_vs_RNYFC_away`: viewport 125,127 rows =
  `total_frames`, per-seg counts exact, **0 out-of-range, 0 value-mismatch vs raw source** (200 sampled); detections
  436,703 candidates / 31,280 frames, candidate counts+values match the raw frame; ball_track 232 = source, 0 invalid.
- **Step 7 FULL METADATA AUDIT — first pass DONE (2026-06-27).** Tools: box-scratch `G:\ballresearch\{audit_store,coverage}.py`.
  `game.json` present **103/103**; `field_polygon` **65/103** (60 trainable); `game_state` **27/103** (the gap = games whose
  phases live only in `play_windows.json`, not yet pulled). **Anomalies (root-caused, not conversion bugs):**
  - `heat__2025.07.22_vs_Fairport_away` (**trainable**) — `game.json` INCOMPLETE: segment 6/22 has `frames=None` (builder's
    ffprobe packet-count failed on that one seg; file present at normal size), so `total_frames` is under-counted ~5,900 and
    the next seg inherited its offset. **Fix: rebuild this game's `game.json`** (re-ffprobe seg 6). 7 `camera__*` non-trainable
    junk recordings are likewise incomplete (don't care).
  - `flash__2026.05.10_vs_Upper_90_FC_home_11.19` — genuine **32-second fragment** (640 frames, single seg `11:19:10–11:19:42`);
    marathon ran it (inferred 160) but the ball model fired once → `det_frames=1`. **Curation call: exclude or merge** into the
    main `...Upper_90_FC_home` game (it's in the DATA_INVENTORY held-out list — should not be).
  - Thin viewports — `heat__2024.05.31_vs_Fairport_home` (82) + `flash__2025.06.14_vs_Vestal_home` (841): the AutoCam
    `-once-processed.mp4.jsonl` sidecars were **truncated** (only 82/841 per-frame lines). Conversion is faithful; viewport
    needs an **AutoCam GUI re-run**. Detections are unaffected (marathon regenerates them; heat__2024.05.31 in progress now).
  - Marathon: **28/72 `.done`** (Python `os.listdir` authoritative; the live probe's `Get-ChildItem` had under-counted to 19),
    in-progress `heat__2024.05.31_vs_Fairport_home`, prefetch active.
  NEXT: rebuild incomplete `game.json`s (re-ffprobe); `play_windows.json` phase fallback; repoint `gamedata.py` +
  `DATA_INVENTORY.md` to the per-video sidecars; re-run `build_sidecars.py` as the marathon finishes (idempotent).
- **Auto field_polygon fill (2026-06-27) — 7 of 13 missing trainable games seeded + staged for review.** Tool:
  box-scratch `G:\ballresearch\fill_field_polygons.py` (CPU only — zero marathon GPU contention; self-contained
  inference, fp16 NCHW 768x384). **Finding: `field_outline_v2.onnx` is Reolink-domain** — confident on Reolink
  (max ~0.80) but weak on Dahua (even a known-good human-polygon Dahua game maxes ~0.70 with only 1 kpt ≥0.5). So the
  existing 61 Dahua polygons were **human-drawn** (`human_field_edit`), not auto. At **thr 0.3** the model yields usable
  outlines on Dahua too. Wrote `field_polygon` + `field_polygon_source=auto_field_outline_v2` +
  **`field_polygon_verified=false`** + `field_polygon_thr=0.3` + `mean_score`. **`--force` guarded to NEVER overwrite a
  human polygon.** Vision-checked all: **7 good** (flash 05.10/05.12, flash 03.21 indoor turf, heat 06.24/07.07/07.09,
  heat 07.13_G3), **3 bad** = sampled indoor-wall/non-field footage (heat 07.11_FF forfeit, 07.12 Niagara, 07.13_19.10) →
  polygons removed, `field_polygon_note` set, flagged needs-manual; **3 failed** = tournament/raw-basis games whose
  game.json middle segment is a synthetic `combined`/raw stem the resolver can't map to a file (Saratoga, Hershey, GUFC).
  **Verification page (live, Tailscale-served):** overlay gallery at
  `https://trainer.goat-rattlesnake.ts.net/static/field_review/index.html` (staged into the running annotation server's
  `training/static/`). NOTE: the in-browser Field/Phases **editors in `annotate.html` are legacy-store-bound**
  (`manifest.db` on D: + `v4_fields`, need tiles for the canvas) so they don't show the new sidecar-store games — for
  drag-edit verification they'd need repointing to `game.json` (follow-up). For now the gallery is view+approve.
- **(2026-06-27) Multi-segment rescue + `game.json`-backed field editor.** (1) Upgraded `fill_field_polygons.py` to
  sample across ALL segments (confidence-median auto-skips warmup/indoor segs) + resolve tournament/raw + nested-dir
  files -> **rescued Saratoga / Hershey / GUFC** (10/10 kpts). Net **10 good auto-seeds**; **3 short Niagara/forfeit games**
  (07.11_FF, 07.12, 07.13_19.10) have **no field footage in any segment** -> polygons removed, `field_polygon_note` set
  (exclude candidates). All vision-verified. (2) Built a **`game.json`-backed field editor** (`training/field_edit_v2.py`
  router + `training/static/field-edit.html`): in-browser drag-edit of the 10-pt polygon for ANY registry game, reading/
  writing the canonical sidecars (background frame decoded from the video; save -> `source=human_field_edit`,
  `verified=true`). Lists all 103 (65 verified / 10 auto-unverified / none / exclude). Live at
  **`https://trainer.goat-rattlesnake.ts.net/static/field-edit.html`** (`/api/fieldv2/*`). Deployed additively into the
  jared annotation checkout (new router file + one `include_router` line, backup `.bak_fieldv2`).
  **INCIDENT (resolved):** first deploy imported `cv2` at module load, but the annotation venv has **av+PIL, no opencv** ->
  crashed the server import -> ~5 min outage. Recovered (reverted append + restart); refixed to **PyAV (`frame.to_image`) +
  PIL** (applies `video_rotation` 180 since PyAV ignores the display tag cv2 honors), re-deployed with **import-tests gating
  the restart** so it can't recur. **Durability caveat:** editor lives as copied files + an untracked append in jared's
  checkout (matches existing pattern there); a git-reset of that checkout would drop it.
- **(2026-06-27) Editor made durable** — committed `field_edit_v2.py` + `field-edit.html` + the `annotation_server.py`
  include on jared's branch in the running checkout (`b1c3f9e`, now git-tracked; generated `field_review/` PNGs left
  untracked; jared's 8 WIP commits not pushed).
- **(2026-06-27) Corrupt-seg `game.json` rebuilt — `heat__2025.07.22_vs_Fairport_away`.** Segment 6/22
  (`...183315_183814..._1B93EE35.mp4`) is **genuinely unreadable** (full-size 459 MB but **no moov atom**; cv2 AND
  ffmpeg-7.0.1 both fail to open it, `-c copy` remux fails — unrecoverable without untrunc-class tooling, not worth it for
  ~4 min of a 21-good-segment game). Set `frames=0` + `note` (dead), recomputed offsets continuous,
  `total_frames=119820` over the 21 readable segments. Marathon-aligned (cv2 grab also yields 0). **Watch:** when the
  marathon reaches this game the dead segment could trip its decode if #25's recovery doesn't catch the moov-less-at-open
  case (monitor will flag a crash/stall). Tool: box-scratch `fix_corrupt_seg.py`.
- **(2026-06-27) play_windows phases — NOT bulk-filled (investigated, unsafe).** `play_windows.json` has 18 entries but
  only **7 carry real GT timestamps** (11 are empty `continue_curve` placeholders). Blocking issues for a bulk
  `game_state` fill: (1) timestamps stored at `fps=20` but real fps ~19.7 -> must remap on actual per-game fps; (2) name
  mapping hits **fragment game.jsons** (pw "Pittsford 5/07" -> `heat__2026.05.07_..._away` = 1,740 frames vs 88-min
  timestamps); (3) ~5 s end drift; (4) no new-store phases editor to verify. Recommendation: handle `game_state`
  **on-demand per trained game** (auto-derive from ball-track + verify), and build a new-store **phases editor**
  (analogous to `field-edit.html`) if we want to verify play_windows seeds. Left the store untouched to avoid bad phases.
- **(2026-06-27) Phase editor built + 6 play_windows games seeded (option A).** VISION-CONFIRMED play_windows
  timestamps are **upload-time, not recording-time**: mapping `flash 05.10` "kickoff" 4:05 lands on an **empty field**
  (timestamp 08:57:03 = exactly 4:05 into the recording, but no players) -> a per-game trim offset exists (same class as
  far-label alignment). So a direct fps map is wrong. Seeded the **6 GT games** (Upper_90, Spencerport, Fairport 5/28,
  Chili, Cleveland, Irondequoit 6/15) into `game_state` with `source=play_windows` as **starting scrub positions only**
  (skipped Pittsford 5/07 -- registry target is a 1,740-frame fragment vs 88-min GT). Built a `game.json`-backed
  **phase editor** (`/api/phasesv2/*` in `field_edit_v2.py` + `training/static/phase-edit.html`): scrub the 5 boundaries
  against decoded frames (`/frame?g=`), save -> `source=human`. Live at
  **`https://trainer.goat-rattlesnake.ts.net/static/phase-edit.html`**; lists 103 (27 manifest-verified, 6 pw seeds, rest
  none). Durable on jared branch (`c5db752`). Tools: box-scratch `map_pw_phases.py`.
- **(2026-06-28) WHISTLE + 40-min phase detector — the 10s-precision solution (EXP-PHASE-02).** Mark's idea: ref whistle
  marks HT/end; halves are 40 min (Guzzetta/heat 2026). Self-calibrating detector (`G:\ballresearch\whistle_phases2.py`):
  detect by whistle PITCH (the ref uses one pitch all game), pick the pitch+structure via the 40-min lock, derive
  kickoff=HT-40 / end=2H+40 snapped to whistles. **Validated <1s on all 4 boundaries of 6/04 Irondequoit vs Mark's
  frame-precise GT** (2:37/42:37/50:16/1:30:09). Scope: **2026 Reolink only** (whistle ~4350Hz needs Nyquist>4.4kHz;
  2024-25 Dahua audio is 8kHz -> whistle cut, which is why EXP-012 failed there). Batch (`whistle_batch2.py`) runs on the
  **trimmed 44.1kHz upload files** (combined.mp4@16kHz is unreliable), maps trimmed->（seg,f) via match_info
  `start_time_offset` (per-game), writes `game_state` source=whistle_40min + `_whistle_meta`. Batch over heat-2026 in
  progress. Next: ball-at-center kickoff refinement for no-whistle-lock games; flash-2026 (auto half-length).

Build order (precious/at-risk data first; verify each on a sample game before bulk):
1. **`game.json` builder** — per game, next to the video on F:. Segments[] with `frames`+`global_offset` (from demux
   packet count = canonical, verified == decoded on 06.08) + `corrupt[]`; **field_polygon** (rescued from manifest.db
   `field_boundary` → fallback v4_fields/gamedata) + `game_state` phase timestamps (rescued from manifest.db
   `game_phases` source=human). **This rescues the 11 unique polygons + 36 unique human phase-sets before any DB drop.**
2. **`ball_labels.jsonl` consolidator** — `D:\training_data\far_label\*\labels.json` (27 sets) → per-game next to video,
   `{seg,f,a,p,src,set,ts}`, provenance preserved. Gets the precious human labels off transient D:. Merge gamedata
   `labels.jsonl`.
3. **`autocam_viewport.jsonl`** — convert the 61 `F:\autocam_data\<gid>\viewport.json` → next to video `{seg,f,v}`.
4. **`autocam_detections.jsonl`** — convert marathon `detections.json` → next to video `{seg,f,d:[[x,y,conf]]}` (run on
   completed games; finalize when marathon hits 72/72).
5. **`ball_track.jsonl`** — migrate gamedata `track.jsonl` → next to video.
6. **Repoint `gamedata.py` (`gd`)** to read the per-game video dir; update `F:\DATA_INVENTORY.md`. Stop writing measurements
   to manifest.db (legacy DBs droppable AFTER the full audit verifies extraction).
7. **FULL METADATA AUDIT (Mark-requested):** iterate ALL ~103 games, assert each has a complete sidecar set —
   `game.json` (polygon + game_state + offset table + corrupt[]) and every available stream (autocam det/viewport,
   ball_labels, ball_track) — emit a per-game completeness report (what's present / missing / rescued-from-where).
   Only after this passes are the manifest.db files safe to retire.

Primitives (locked): point `[x,y]` · detection `[x,y,conf]` · viewport `[cx,cy,w,h]` · polygon `[[x,y]]`. Tooling
developed in-repo (generic data plumbing — `training/data_prep/`), synced to the box via git branch to run on F:/D:.

## OVERNIGHT AUTONOMOUS RUN — persistent tracker (2026-06-26, ~8h, Mark asleep, no feedback)

**This is the durable todo so nothing is lost across context compaction.** Update it as work advances.
Discipline every step: recall is the untouched GPU priority; all aux work CPU-only/low-priority; verify
before reporting; CHECK don't assume (projects-root CLAUDE.md rule #7); state lives here in committed docs.

### DONE since this tracker started (2026-06-26)
- **MARATHON PREPROCESSING BUG — Dahua 36% vertical squish — FOUND, FIXED, FULL RERUN LAUNCHED (2026-06-26 ~11:30).**
  Verifying the just-completed AutoCam-input ground truth (input `[1,3,480,1600]`, isotropic-to-1600-wide +
  ceil-pad-to-32, RGB/255/fp32 — proven by live Frida capture; F:`DETECTION_PIPELINE.md`) against the actual
  marathon code revealed a serious defect the capture-pass missed. **Channel order was fine** (`gen_detections_all.py:242`
  does `COLOR_BGR2RGB` + `/255` + fp32 — the earlier "make-or-break unknown" is resolved OK). **But the marathon
  hardcoded `AC_H=448` anisotropic for ALL games**, while AutoCam's height is source-AR-dependent
  (`H=ceil(srcH*1600/srcW/32)*32`). Probing every trainable source video: **two resolutions** — 7680x2160 Reolink
  (23 games, AutoCam feeds 1600x**480**; 448 ≈ 0.4% off, fine) and **4096x1800 Dahua (50 games, AutoCam feeds
  1600x704; 448 = a 36% vertical squish)**. All 10 already-generated games were Dahua → all squished. **A/B on 300
  real Dahua frames (same fp32 model, only geometry differs): 84% of confident top-1s agree (median 1.1 px) but
  ~16% lock onto a DIFFERENT object (p90 144 px, max 1501 px) + a systematic -8 px bias — confident-wrong labels
  the off-field/static/jump filters can't catch (~1-in-6 Dahua labels).** **FIX:** `run_worker` now computes
  per-game `ISO_H=round(srcH*1600/srcW)` + `AC_H=((ISO_H+31)//32)*32`, isotropic-resizes to `1600xISO_H` +
  **bottom-zero-pads** to `AC_H`, de-scales `sx==sy==srcW/1600`, and builds a fixed-shape fp32 model per height
  (`...fp32s_1600x704.onnx` Dahua / `...fp32s_1600x480.onnx` Reolink — both pre-built + DML-fused). Validated
  end-to-end (Dahua→704, Reolink→480, sane dets). **Stopped the marathon, wiped the 10 squished Dahua outputs
  (viewport.json preserved), relaunched against all 72 trainable from scratch (new parent, DML, first game on the
  704 model, 7.1 infps).** Box-scratch script backed up `.bak_448squish`; F: doc corrected (the prior
  "~0.4%, most games fine" was Reolink-only and wrong for the Dahua majority). 704 is ~25% slower/frame than the
  wrong 448 — correctness over speed; ETA ~3-4 days.
  **Audited the TRAINED MODEL side too (per the new isotropic-everywhere rule):** `build_heatmap_crops` →
  `_native_iso_warp` → `CropIsoWarp` scales height by the SAME factor as width (`final_h = band_h*target_width/src_w`,
  `points()` applies one `scale` to x AND y) → balls stay round. The `AnisoWarp`/`FieldWarp` option is the
  *intentional* perspective dewarp (depth normalization), applied identically at train + inference (no mismatch),
  not a uniform squish. **So our trained models never inherited the squish-class bug — it was unique to feeding
  AutoCam's fixed pretrained YOLO a distorted input (a train/inference geometry mismatch on an external model).**
  Only the reference_model/label-gen path needed the fix.
- **DML inference SPED UP — root cause found, FIXED, marathon SWITCHED (2026-06-26 ~09:00).** The earlier
  "DML is ~155 ms/frame, GPU-inference lever is closed" verdict (CUDA bullet below) had the WRONG root cause.
  ORT profiling of OUR path showed only **~16 ms of real GPU kernel time per inference vs ~135 ms wall — ~89%
  was NON-kernel overhead**, not fp16 compute (the convs are ~9-16 ms total). **Root cause:** the ball_detector model
  has a **dynamic input** (`['batch',3,'height','width']`) and an **in-graph YOLO decode that rebuilds its anchor
  grid at runtime** (Range/Expand/ConstantOfShape/Reshape/Gather). ORT can't constant-fold that subgraph
  (symbolic shapes + the ops are fp16 with no CPU fp16 kernel → the "Could not find a CPU kernel … can't
  constant fold" warnings), so the **DML EP splits the net into many partitions with a CPU↔GPU sync on every
  boundary** — that's the 130 ms. Session-options levers (free-dim override alone, `ORT_ENABLE_ALL`, IoBinding)
  did NOT help (138→130 ms) — it had to be a **graph-level rewrite**. **FIX:** derive a **fixed-shape
  (1×3×448×1600) fp32 copy** of the model (`ensure_fixed_fp32_model()` in `gen_detections_all.py`, cached at
  `D:\detect_work\ball_detector_fp16_dec.onnx.fp32s_1600x448.onnx`) → ORT constant-folds the grid and **FUSES the whole
  net into ONE `DmlFusedNode`** (one dispatch, zero per-op sync; 445 nodes → fused). Pascal runs fp32 fine and
  its fp16 path isn't faster here, so fp32 costs nothing. **Measured (equal-contention A/B, identical frames):**
  pure detect **134→71 ms** synthetic (~1.9×); end-to-end **Dahua 215→149 ms, Reolink/processed 153→111 ms**.
  **Live, post-switch, uncontended:** the resumed decode-heavy Dahua game runs **8.88 infps / 112.6 ms vs 7.18
  infps / 139 ms before = 1.24× on this DECODE-bound game** (detect ≈1.9×; **decode is now the floor** on Dahua —
  see NVDEC lever). Detect-bound games (cheap-decode) gain more. **Correctness gate PASSED** (same model+provider,
  fp32 vs fp16 numerics only): top-1 detection matches the fp16 marathon **97.5% (Dahua) / 100% (Reolink)** within
  3 px + 0.03 conf, median dx **0.78 / 0.32 px**, conf delta <0.013 everywhere; only marginal sub-0.05-floor tail
  candidates churn (filtered downstream anyway). **SWITCHED:** stopped the fp16 marathon (parent PID 10120),
  deployed the updated script, relaunched detached (**new parent PID 12124**, worker IDLE prio, `DmlExecutionProvider`
  active — no CPU fallback), which **RESUMED the in-flight Dahua game from its checkpoint** (no recompute; that one
  game's `detections.json` is fp16 up to the resume frame + fp32 after, within tolerance). fp16 run log archived
  `marathon_fp16_20260626_085109.log`; prior code `gen_detections_all.py.bak_fp16_20260626_085109`. `run_marathon.cmd`
  unchanged (the fix is internal to `gen_detections_all.py`).
- **recall_train.py — FINISHED.** EXP-BALL-14 documented: **far-band loss weighting is NEGATIVE** — K0 control
  (no far-weight) beats K4 on both splits (hard 0.348 vs 0.239, normal 0.069 vs 0.039) + lower variance.
  Abandon loss-weighting; the lever is venue DIVERSITY (→ the detection marathon). GPU now free.
- **viewport indexer — DONE (agent a158bf6).** `index_viewports.py` extracted **61 registry games / 7.23M
  viewport frames** → `F:\autocam_data\<gid>\viewport.json` (schema `autocam_viewport_v1`; `xy`=smoothed camera
  center; **frame_base=1**, 0-based decode = f-1). Vision-verified Dahua + Reolink. 0 parse failures.
  UNMATCHED/flag-for-Mark: Baltimore Mania g1-3 + MCC tournament (no registry entry); tournament multi-game
  sidecars written to per-sidecar subdirs (Hershey/GUFC/Clarence/Saratoga/lancers). README per game.
- **detection orchestrator — BUILT + LAUNCHED (agent ad4bf2d).** `gen_detections_all.py` (idempotent/resumable,
  per-game child procs for crash isolation, det0615 schema). **MARATHON RUNNING** (see below).
- **CUDA-vs-DML inference bench — DONE; verdict STAY ON DML (2026-06-26 ~08:10).** Tested switching the
  marathon's ball_detector inference from DirectML to `onnxruntime-gpu` / `CUDAExecutionProvider` on the GTX 1060.
  **CUDA setup SUCCEEDED** (separate venv `G:\ballresearch\ort_cuda\.venv`: onnxruntime-gpu==1.24.4 — same
  ORT version as the marathon's DML build — + opencv-python/numpy/av; CUDA12/cuDNN9 DLLs reused from the
  proven torch cu124 stack `G:\v4bench\wt\.venv\Lib\site-packages\torch\lib` via `os.add_dll_directory`).
  `CUDAExecutionProvider` initializes + creates a real InferenceSession on `ball_detector_fp16_dec.onnx`. **BUT CUDA
  is ~20% SLOWER, not faster:** pure inference (sess.run) **CUDA 177 ms vs DML 147 ms**; full detect()
  **CUDA 188 ms (5.3 fps) vs DML 155 ms (6.5 fps)**, identical on Dahua 4K and Reolink 8K (preprocess ~2 ms,
  so it's pure GPU compute). **Root cause: Pascal GP106 (cc 6.1) has crippled FP16 throughput (~1/64 of FP32);
  ORT-CUDA runs the fp16 model's kernels in fp16 and eats that penalty, while DirectML handles the fp16 model
  more favorably.** The premise "CUDA 3-6x faster" does NOT hold on this hardware+model. Decode ceilings
  measured: **Dahua 23 infps (inference-bound), Reolink 8K 6.4 infps (decode-bound)** — so a slower inference
  would actively slow the inference-bound Dahua games. **Correctness gate PASSED** (CUDA path is correct, just
  slow): CUDA-vs-DML on the same frames match within fp16 tolerance — TOP-1 candidate within ~5 source-px
  (~2px in 1600-wide model space) and conf delta <=0.012; NN-matched bulk candidates mean |dxy| 1.7px (Dahua)
  / 2.3px (Reolink); only a ~3% low-conf tail near the 0.05 floor churns on NMS tie-breaks (inherent to any
  provider swap). **DECISION: marathon stays on DML — NOT switched. `run_marathon.cmd` unchanged, marathon venv
  untouched, F:\autocam_data not polluted (test artifacts isolated in `G:\ballresearch\ort_cuda\`).** The DML
  marathon ran undisturbed throughout (advanced 6 -> 7 .done games during the bench; infps dipped transiently
  to ~6.4 under brief shared-GPU test load, recovering to ~6.8). Bench harness kept at
  `G:\ballresearch\ort_cuda\cuda_bench.py` for re-test if an fp32 model or a non-Pascal GPU appears.

### In-flight background jobs
- **DETECTION MARATHON (#27) — RUNNING.** `run_marathon.cmd` → `gen_detections_all.py --provider dml --stride 4
  --trainable-only`, detached, worker IDLE prio. Work-list **65 trainable games remaining**. **As of 2026-06-26
  ~09:00 running the DML fp32-static FUSED model (new parent PID 12124, ~1.9× faster detect)** — **8.9 infps on
  the decode-bound Dahua game** (was 7.18), more on detect-bound games; **decode is now the floor** (see the
  DML-speedup DONE bullet above + NVDEC lever below). Writes `F:\autocam_data\<gid>\detections.json` + `README.detections.md` (avoids the
  indexer's README.md). Log: `G:\ballresearch\reference-label\marathon.log`. Resumable: `.done` + `.progress.json`.
  **After trainable-only completes (.done=72), re-run WITHOUT `--trainable-only`** for the remaining ~29 games.
  **REAL ETA (measured 2026-06-26 01:15): ~75 min/game for Dahua 4096x1800; the 16 Reolink 8K games ~3-4x
  slower → trainable run ≈ 4-6 DAYS** (decode-bound, not the 3 I first estimated). **SPEEDUP LEVERS FOR MARK
  (not done autonomously — would risk disrupting the stable run): (a) NVDEC hardware decode (cv2.cudacodec /
  PyAV cuvid) → potentially <1 day; (b) 2 parallel instances on disjoint `--games` halves → ~2x (watch 16 GB
  RAM). Left the single stable run going; reliable > fast-but-disrupted.**
  **QA GATE PASSED (2026-06-26 02:20, game 1 `flash__2024.05.01_vs_RNYFC_away`, 9.2 MB detections.json,
  18375/30960 frames with top-conf>0.5):** vision-checked 3 high-conf frames — detections are structurally
  CORRECT (valid source-px coords, on-field, clustered near players, right scale, det0615 schema). The top-1
  is occasionally a high-conf FP on grass — EXPECTED (AutoCam raw-ball_detector argmax is often a FP; that's the
  selection problem). Capturing the full per-frame [x,y,conf]×20 candidate set is the deliverable. Orientation
  verified: orchestrator uses `corrected_video` with `needs_flip=False` → no flip mismatch. Marathon data is
  GOOD; let it run. Downstream consumers: top-1 ≠ ball; use the candidate set + selection/tracking.
- **nulldecode_scan_v2.py — PAUSED at 50/360 (resumable).** Paused 2026-06-26 00:42 because it competes with
  the marathon for CPU decode AND its results are UNRELIABLE under sustained marathon load: it flagged 2 Upper90
  (2026.05.10) segments (100259@101.9s, 100759@92.1s) as CORRUPT, but the marathon's heavy 8K decode is the
  exact load that caused the ORIGINAL false positives — and Upper90's 092759 segment was already proven clean by
  3 idle decodes. The re-verify-×2 defense is defeated by *sustained* load. **These 2 flags are SUSPECT, not
  confirmed — re-run the scan on an IDLE box (post-marathon) to trust it.** 06.08 remains the only CONFIRMED
  corruption. (jsonl preserved; resume: relaunch nulldecode_scan_v2.py on an idle box — it skips done files.)

### REMAINING POST-RECALL GPU QUEUE (after / alongside the marathon)
- **N=16 curve rerun (#24)** — reuse `crops_game` + 06.08 decode-skip; 5th curve row. NOTE: marathon uses the
  GPU (DML, light) + CPU decode (heavy); N=16 (CUDA training) could co-run since GPU is mostly idle during the
  decode-bound marathon — but watch CPU/RAM contention. LOW value (flat curve) — defer unless idle.
- **6/15 AutoCam broadcast (#21)** — needs `bEnumerateHWBeforeSW=1` + GPU. Deferred.
- **SPEEDUP LEVER (investigate, don't block):** ~7 infps. NOT purely decode-bound as previously thought —
  measured decode ceilings are Dahua **23 infps** (inference-bound) and Reolink 8K **6.4 infps** (decode-bound);
  DML inference is ~155 ms/frame (~6.5 fps). **CUDA was TESTED 2026-06-26 and is ~20% SLOWER than DML** (Pascal
  fp16 penalty — see CUDA DONE bullet). The GPU-inference lever was **NOT actually closed**: the real bottleneck
  was the dynamic-shape in-graph YOLO-decode subgraph forcing per-op CPU↔GPU sync (only ~16 ms of ~135 ms was
  kernel time), **now FIXED 2026-06-26 ~09:00 via DML fixed-shape fp32 graph fusion (~1.9× faster detect; detect
  134→71 ms; see the DML-speedup DONE bullet)**. With detect ~halved, **decode is now the floor**, so the
  remaining levers are decode-side: **(a) NVDEC hardware decode** (cv2.cudacodec / PyAV cuvid) for the
  decode-bound 8K Reolink games; **(b) 2 parallel marathon instances on disjoint `--games` halves** (~2×, watch
  16 GB RAM). Marathon is resumable so switching decode mid-run loses nothing.

### As-they-land (event-driven)
- **Recall done** → analyze K4-vs-K0, write **EXP-BALL-14** to EXPERIMENTS.md (committed, not pushed), decide next.
- **Scan done** → report clean inventory; document.
- Both verdicts → fold into this STATUS.

### Gap-filler (no GPU; some gated)
- **#23 reconcile uncommitted research on `G:\v4bench\wt`** — GATED: recall imports world_model from there;
  do NOT modify until recall finishes. Then commit/push or confirm superseded.
- **Branch content scrub PREP** (AutoCam/reference_label refs → F: archive) — review only, execute at PR-prep.
- Label sets ready for Mark (no action needed, just don't break): heat_0615_lowconf_visible (124),
  spc_tracker_uncertain1 (118), heat_0527_c (93), Cleveland…seg12 (77).

### Open forks PARKED (need Mark; do NOT block on them)
- #26 faithful AutoCam-viewport-vs-tracker divergence set — needs a 2024 viewport game's ball_detector stream
  (rides on #27's output), post-recall.

### Done earlier this session (do not redo)
v0.5.3 merged+tagged+deployed (corrupt-segment reactive recovery, PR #92); zombie download cleared; Upper90
proven clean (scan false-positive); 06.08 = only real corruption; disk reclaimed to ~85GB G:.

---

## Active focus: targeted far-RECALL training experiment (EXP-BALL-13); data-scaling curve halted at 4 rows

Branch: `feat/homegrown-ball-detector` (worktree `../soccer-cam-reference-label`). All curve/reference_label
runtime lives in **server scratch `G:\ballresearch\reference-label\`** (per CLAUDE.md: no RE/one-off scripts in
the OSS repo); only the generic `training/data_prep/reference_label_dataset.py` is repo-resident. The v4-heatmap
focus below is still the architecture — the reference-label curve is its data-scaling study.

### 2026-06-25 — Curve HALTED at 4 rows (N=16 native crash); pivot to recall experiment; N=16 deferred
- **Data-scaling curve is DONE-ENOUGH at N=1/2/4/8.** Those 4 rows already answer its only question: more games on
  the current recipe does NOT improve recall (HARD R15 0.39/0.22/0.36/0.33; NORMAL R15 0.155/0.081/0.153/0.009 —
  flat/noisy, N=8 regressed). The lever is the RECIPE, not data volume.
- **N=16 was crash-looping, not slow.** The orchestrator relaunched iter_run ~25× over 2h (every ~5 min, GPU idle),
  each FAILED rc=1 with **no Python traceback**, dying deterministically while building crops for game
  `guzzetta__2026.06.08_vs_Hilton_Heat_Flaitz` (its crop dir never gets an `index.json`). No-traceback + native =
  a PyAV decode segfault (the known `0xC0000005` on this box) or a 16 GB-RAM OOM on that one game's video — an
  environmental crash, NOT a code bug. G: had 20 GB free (not disk). **Halted the orchestrator** (PID 3620/17348);
  `curve.jsonl` preserved at 4 rows.
- **Decision (Mark, 2026-06-25): pivot to the recall experiment now; defer N=16.** A 5th point on a flat line,
  gated behind debugging one game's native crash, is near-zero value. Plan: (1) launch EXP-BALL-13 recall on the
  freed GPU; (2) a CPU sub-agent debugs/re-encodes the 06.08 video in parallel; (3) run N=16 AFTER recall finishes,
  with the fixed video. The recall run does NOT use 06.08, so it sidesteps the crash entirely.

### 2026-06-24 — SYNTHESIS: the gap is FAR-ONLY and DETECTOR-bound; selection thread closed (EXP-BALL-08..12)
- **The whole "5× worse than AutoCam" was a far-third measurement artifact.** Re-scoring on clean human GT
  with the circular AutoCam baseline removed (EXP-BALL-08): honest AutoCam = **0.748** viewport (not 0.958).
  Per-band selection success climbs **0.27 far → 0.57 mid → 0.71 near** (EXP-BALL-10); near/mid argmax is
  already ≈ AutoCam *before any tracking*. The only hole is the **far third**.
- **Far is NOT a tracker problem.** Our shipped meters-Viterbi/Kalman `track_ball` adds nothing on far
  (0.153→0.153) and Kalman *hurts* — its 6 m/frame teleport gate hard-forbids the correct far candidate as an
  "impossible jump" (82.5% of recoverable misses; median forbidden displacement 67 m, because far m/px is
  0.09–0.19) (EXP-BALL-11). The reference's far-follow has **no selection intelligence** — per-frame argmax →
  ~3 s recency-weighted *pixel*-space moving average, no candidate set, no outlier rejection (RE in F: archive).
- **Decisive test (EXP-BALL-12):** the dumb pixel-smoother **more than doubles** our shipped tracker on far
  (0.153 → 0.342) and beats both Viterbi variants — but caps there. Oracle decomp: a *perfect* per-frame
  selector = **0.811** with no smoothing, collapses to **0.369** through the same 2.5 s smoother (smoothing is
  a ~16–19 m floor by construction); our smoother (0.342) already sits on it. Our detector's far argmax is only
  **13.5 % ball-centered** (median 25.6 m off).
- **Verdict / where work goes now:** (1) **Detector far-RECALL is the dominant remaining wall** — the venue-
  diversity curve + new far-label sets are the *only* path to AutoCam-class far; **no more selection
  engineering is warranted.** (2) **Banked, not yet shipped:** simplify the far-band selector to the dumb
  pixel-smoother (or at minimum drop the teleport gate behind a far-band flag) for a cheap ~2.2× far win —
  **gated on a near/mid no-regression check** that needs a continuous near/mid candidate stream (GPU/decode →
  post-curve). (3) **Flagged for a post-curve detector experiment:** does running our detector at the
  reference's operating input width raise far argmax? (Conflicting RE notes on that width; resolve against
  the F: archive RE doc before trusting either.)
- All five experiments CPU-only; the data-scaling **curve (N=8) was confirmed byte-undisturbed** throughout.
  Committed EXP-BALL-08..12 to EXPERIMENTS.md (`7b17f52`→`fef63c5`), branch not pushed.

### 2026-06-24 — Rebuilt 6/15 FAR set `heat_0615_gaps1` GAME-WIDE from complete dets — Mark's 51 labels preserved
- **`heat_0615_gaps1` was only the early game** (53 frames, built from a *partial* detection snapshot at
  ~frames 0–15980). Now that `detect_0615.py` is **DONE (5408/5408, `det0615\ball_dets_0615.json`)**, rebuilt
  it GAME-WIDE: far (cy≤700) + gap/lost-far + low-conf-far across the WHOLE active-play game.
- **191 frames total** (was 53): **142 newly-added** game-wide candidate frames (reason mix: 88 lowconf+far,
  28 lowconf+far+gap, 15 far, 7 far+gap, 4 lowconf±gap) + **49 force-included** Mark-labeled frames not already
  candidates (2 of his 51 were already selected). **108 AutoCam-seeded** (pre-seeded top-1 as the hint;
  gap-only frames center-seeded). Selection: Mark's canonical `play_windows.json` window gate
  `[1902,49459)∪[58117,105714)` + the human-tightened polygon (`field_polygon_0615.json`, `human_field_edit`)
  + detection-density active refine + temporal-spread (best-score per bin, span 320–98440).
- **MARK'S 51 LABELS PRESERVED (the critical constraint).** `labels.json` is owned by the SERVER (keyed by
  `frame_idx`, written only by the `/result` POST), NOT the builder — the builder clears ONLY `strips/` and
  rewrites `manifest.json`, never `labels.json`. **All 51 of Mark's labeled `frame_idx` are force-included in
  the new manifest** (read from `labels.json` at build time and forced into the selection so each labeled
  frame's strip is re-decoded and shows as done, not orphaned). New builder
  `G:\ballresearch\reference-label\build_0615_set_gamewide.py` (copy; reads a `ball_dets_0615_gapsfull_snap.json`
  snapshot; **seek-based PyAV decode** ~3 min vs ~15 min sequential; existing `build_0615_set*.py` +
  `heat_0615_normlowconf1` untouched). Defensive `labels.json` backup kept at
  `det0615\heat_0615_gaps1_labels.bak_*.json`.
- **Verified live (no restart):** `labels.json` byte-identical (51 labels, 9851 B, LastWrite unchanged).
  `GET /api/far-label/heat_0615_gaps1` → 200, **n_frames=191, labeled=51, n_mark_labeled=51**; list shows
  191/51 (and `heat_0615_normlowconf1` still 116/4, untouched). **All 51 Mark `frame_idx` present in the new
  manifest, 0 orphaned labels.** `/strip/{i}` → 200 ~5.5 MB for new far frames (16300, 18680, 98440) + Mark
  frames (320, 10000). **Vision-checked NEW far frame 18680** (lowconf+far, autocam=true): small far ball
  high on the field near the far touchline, AutoCam hint crosshair on it, inside the green polygon — exactly
  the AutoCam-weak far case the set targets.
- **Ready-to-click URL:** `https://trainer.goat-rattlesnake.ts.net/static/far-label.html?set=heat_0615_gaps1`
  (140 frames still unlabeled; F far-sweep / click ball / N not-visible / O out-of-play).
- **All protected jobs alive + undisturbed afterward** (CPU-only build): orchestrator (3620, running N=4),
  iter_run (280, N=4 worker), `detect_0610.py` (6900, advancing 300/5736), annotation 8642 (9688) — no
  restart; `curve.jsonl` unchanged (2 rows N=1,N=2). See EXP-BALL-05.

### 2026-06-24 — Built 6/15 hard-NORMAL low-conf active-learning set `heat_0615_normlowconf1` (EXP-BALL-05)
- **The detector's bottleneck is NORMAL play, not far balls** — the corrected curve's own rows prove it:
  NORMAL R15 = 0.155 (N=1) / 0.081 (N=2) vs AutoCam 0.958/0.748; HARD R15 = 0.386/0.22 vs AutoCam 0.11. So
  the highest-value human GT now is **hard-NORMAL** frames: ball in the mid/near field where AutoCam is
  genuinely uncertain (low-conf) — the normal-field discrimination cases (true ball vs players/shadows/
  corner flags/goalmouth clusters) the model keeps failing.
- **Built `heat_0615_normlowconf1` (116 frames)** from the now-COMPLETE game-wide CPU AutoCam dets
  (`det0615\ball_dets_0615.json`, snapshotted first). Selection: **NORMAL band cy>700** (excludes the far
  third the existing FAR sets cover at cy≤~480-700) + **low conf [0.08,0.40)** (above the 0.05 floor, below
  AutoCam's ~0.40 confident threshold) + ambiguous (close 2nd candidate); gated to Mark's active-play
  windows; **excluded the 53 `heat_0615_gaps1` frames** to avoid dup labeling; temporal-spread for game-wide
  diversity (span 1980-102120). Yields: 1073 NORMAL-band → 464 NORMAL&low-conf → 116 selected. AutoCam top-1
  pre-seeded as the hint (`autocam:true`, `hint_conf` recorded). New builder
  `G:\ballresearch\reference-label\build_0615_normlowconf.py` (copy; existing builders + `heat_0615_gaps1` untouched).
- **Manifest `band:"normal"`, `far_cut:0`** so the labeler classifies NO frame as "far" — these are reached
  via the **Next-unlabeled (U)** sweep / the pending auto-advance fix, NOT the far (F) sweep (every frame is
  reachable today via `gotoUnlabeled`, which has no far/autocam gate; the AutoCam hint still renders).
- **Ready-to-click URL:** `https://trainer.goat-rattlesnake.ts.net/static/far-label.html?set=heat_0615_normlowconf1`
  (use **U / "Next unlabeled"**; C accept AutoCam guess, click to correct, N not-visible, O out-of-play).
- **Verified live (no restart):** `GET /api/far-label/heat_0615_normlowconf1` → 200, 116 frames, band=normal;
  listed in `/api/far-label`; `/strip/{i}` → 200 ~5.4 MB. **Vision-checked 4 strips** (hint+polygon overlay):
  all NORMAL mid/near band, on-field, genuinely uncertain (conf 0.10-0.31; FP-on-player / at-feet / goalmouth
  — exactly the discrimination bottleneck). **All protected jobs stayed alive** (orchestrator 3620, iter_run
  280); `detect_0615.py` finished cleanly on its own (DONE, 5408/5408); curve.jsonl unchanged. See EXP-BALL-05.

### 2026-06-24 — 6/15 Irondequoit field polygon wired into the v4 field editor for human tightening
- **Goal:** let Mark drag-tighten the auto-detected 6/15 field polygon instead of redrawing it.
- **Created v4-field-store entry** `D:\training_data\v4_fields\heat__2026.06.15_vs_Irondequoit_away\`
  (3 files, matching the existing siblings' schema exactly):
  - `frame.jpg` — full-res 7680x2160 active-play frame (frame ~50000, t=2523.4s, mid first-half),
    extracted CPU-only via **PyAV** (no GPU; curve untouched).
  - `polygon.json` — the auto polygon pre-loaded as the draggable starting shape (10 pts), copied from
    scratch `G:\ballresearch\reference-label\det0615\field_polygon_0615.json`, **source kept
    `auto_field_detection_unverified`** so Mark's first Save flips it to `human_field_edit`.
  - `meta.json` — `{game_id, src_w:7680, src_h:2160, canonical_paths:[the scratch polygon JSON]}`.
- **Editor (the SAME annotate.html field editor, v4 branch on port 8650, served live by uvicorn from
  `G:\v4bench\wt`):** the server's `_v4_store_by_game()` resolves a game by `meta.json["game_id"]`
  (NOT dir name) and the GET/POST `/api/field-boundary/{game}` endpoints branch to this store when the id
  matches. **No restart needed** — the resolver re-scans the dir on every request; verified the new game
  appears live.
- **Ready-to-click URL:**
  `http://trainer.goat-rattlesnake.ts.net:8650/static/annotate.html#field/heat__2026.06.15_vs_Irondequoit_away`
  (the Tailscale **root `https://...` maps to port 8642**, the OLD checkout WITHOUT v4 support — must use
  **`:8650` over http**, the v4 editor's direct tailnet bind).
- **Verified end-to-end (live, read-only):** list shows 6/15; GET polygon → 200, 10 pts, src_w/h 7680/2160,
  endpoints match the source polygon; panoramic frame → 200 image/jpeg (6.70 MB full-res frame); browser
  render shows the frame + green polygon overlay with draggable corner handles (polygon is geometrically
  loose on far/right edges — the intended tightening target). All protected jobs still alive afterward.
- **PROPAGATION after Mark saves (automatic + manual):** the v4 POST handler writes the tightened polygon
  to BOTH `polygon.json` (source→`human_field_edit`) AND every `meta.canonical_paths` entry — so the
  scratch `det0615\field_polygon_0615.json` is updated **automatically on Save** (that's why it's the
  canonical path). The far-label builders (`build_0615_set*.py`) read that scratch file at build time, so a
  rebuild picks it up with no extra sync. **Still manual:** if 6/15 has already archived to
  `F:\archive\ball_reference_label\guzzetta__2026.06.15_vs_Irondequoit\` with a baked-in field polygon, re-copy the
  tightened polygon there too (the curve's crop builder reads the archived copy). Until then, nothing else
  to sync — the v4_fields store is itself on the resolver path.

### 2026-06-24 — 6/15 Irondequoit active-play windows persisted + wired into the active-play filter (EXP-BALL-04)
- **Persisted Mark's exact active-play windows** for `heat__2026.06.15_vs_Irondequoit_away` in the EXISTING
  canonical store **`G:\ballresearch\play_windows.json`** (the 2026 active-play store consumed by
  `gamedata_sources.play_windows()` / `iter_run.py` / `orchestrator.py`; 2024-25 games use `manifest.db`
  `game_phases`). Keyed **`guzzetta__2026.06.15_vs_Irondequoit`** (the `ball_reference_label` archive-dir convention
  every existing entry uses; Heat archives carry the legacy `guzzetta__` prefix). Frames computed at the
  raw video's **true 19.815 fps** (verified `average_rate=19.8149`, 108160 frames) — NOT the `FPS=20` proxy
  the other 2026 entries use: kickoff f1902, halftime [49459,58117), game-end f105714 → ACTIVE PLAY
  `[1902,49459) ∪ [58117,105714)` (88% kept). Backup `play_windows.json.bak_0615_*`.
- **Wired into the far-label builders** `build_0615_set.py` (full) + `build_0615_set_partial.py`: added an
  AUTHORITATIVE window gate (`active &= {f: inplay(f)}`, reading the canonical windows) right after the
  detection-density `active` set, so the density/motion proxy only refines within Mark's windows and warmup/
  halftime/post-game is hard-excluded. **NOT re-run** — the full rebuild waits for `detect_0615.py`; the
  partial set Mark is labeling is untouched. Backups `build_0615_set*.py.bak_winsgate_*`.
- **Training-data path needs NO code change:** `iter_run.py` already gates crops with `inplay(base+f)` from
  this same JSON, so once 6/15 archives to `F:\archive\ball_reference_label\guzzetta__2026.06.15_vs_Irondequoit\`
  the curve selection + crop builder arm automatically.
- **Verified (read-only):** dry-run mask f1000✗ f5000✓ f52000✗ f70000✓ f106000✗ all PASS (half-open
  boundaries); the builder's active-set on the LIVE partial detections dropped exactly the 96 pre-kickoff
  warmup frames (0–1900). **All three protected jobs still alive** afterward (orchestrator 3620, iter_run
  15576, detect_0615 3628; detect advanced 25980→27980; `curve_gpu.flag=2` unchanged).

### 2026-06-24 — Added 6/15 Irondequoit game to the archive (pending detections; additive, curve untouched)
- **New game archived + registered: `heat__2026.06.15_vs_Irondequoit_away`** (Reolink, 19 segments).
  Raw full-field + segments + combined copied to `F:\Heat_2012s\2026.06.15 - vs Irondequoit (away)\`
  (size-verified: raw 14,225,519,643 B, combined 14,380,725,627 B, 19 segs 14,389,654,529 B — all match
  source `D:\soccer-cam-storage\2026.06.15-18.27.13\`). Added to `F:\training_data\game_registry.json`
  (now 103 games; backups `game_registry.json.bak_*` kept) with `trainable=false`, `has_labels=false`,
  and a new `detections_status` note = **pending**.
- **NOT yet trainable — no detections.** AutoCam ball-detection **crashed on 6/15** (RDP-GPU contention);
  the `.mp4.jsonl` sidecar is empty. So there is **no ball_reference_label entry** and **no `F:\gamedata`
  labels** for this game — it is invisible to the running curve (`iter_run.py`/`orchestrator.py` select
  from `F:\archive\ball_reference_label\` + `gamedata.py has_labels`). **Verified the orchestrator + iter_run
  were still running and curve.jsonl unchanged after this work** — purely additive.
- **Why it matters (see GAMES.md):** 6/15 is the **FIRST game shot after the 2026-06-15 Reolink contrast
  calibration** (DECISIONS 2026-06-15) — high-value for far-ball detection IF the calibration helped.
  Prioritise it for detections + a pre/post-calibration far-ball-contrast comparison once labeled.
- **ACTION to make it trainable:** post-curve reference-label run (`ball_detector_fp16_dec.onnx` @ mw 1600 →
  `F:\archive\ball_reference_label\<game>\`) **or** human far-labels — do NOT contend with the curve's CUDA job.

### 2026-06-24 — Built 6/15 far-label CONFIRM set `heat_0615_gaps1` from PARTIAL CPU detections (curve untouched)
- **Built a 53-frame high-value far-label set from the in-progress CPU AutoCam detection job**
  (`detect_0615.py`, stride-20, still running — covered ~frames 0–15980 / 800 sampled at build time).
  Set: `D:\training_data\far_label\heat_0615_gaps1\` (53 strips + `manifest.json`), served at
  `https://trainer.goat-rattlesnake.ts.net/static/far-label.html?set=heat_0615_gaps1`
  (`GET /api/far-label/heat_0615_gaps1` → 200, 53 frames; `/strip/{i}` ~5.6 MB full-frame JPEGs).
  Reason mix: 40 far, plus lowconf/gap; **43 AutoCam-seeded (Mark confirms hint), 10 gap (Mark labels)**.
  Confirmations persist by `frame_idx` in the server's `labels`, so the later game-wide rebuild loses nothing.
- **Field polygon was NOT empty** — `det0615\field_polygon_0615.json` already held a valid 10-pt human
  field edit (`source: human_field_edit`); vision-checked against a 6/15 frame, traces the field tightly.
  No ONNX/approx polygon needed.
- **Builder:** `build_0615_set_partial.py` (copy of `build_0615_set.py`, TARGET 160→60, reads a snapshot
  `ball_dets_0615_snap.json` not the live file, and **seek-based decode** instead of sequential — 56 s vs
  ~15 min for the full clip). All CPU (`G:\v4bench\wt\.venv`); **GPU curve never touched.**
- **Verified after the work:** `orchestrator.py` (3620), `iter_run.py` (15576), and `detect_0615.py` (3628)
  all still alive; `detect_progress.json` advanced 700→900 across the session; `curve_gpu.flag=2` unchanged.

### 2026-06-24 — Curve was silently broken; FIXED and re-launched. GPU running. (the headline)
- **The data-scaling / venue-diversity curve has NOT honestly run yet.** The prior `curve.jsonl`
  (N=1,2,4,5,8,16, dated 6/19–6/23) is **INVALID**: it was produced by a stale `iter_run.py` that
  silently trained on **only ~4 games at every N** (12/16 games hit a now-deleted `"NO polygon … skip"`
  path; N=16's own log says `train roots (4 games)`). The curve was flat *by construction*. Quarantined
  to `curve.jsonl.buggy4games_20260624_081941`. See EXPERIMENTS.md EXP-BALL-02 + DECISIONS 2026-06-24.
- **Polygon fix VERIFIED (this session):** the current `iter_run.py`'s `resolve_polygon()` (canonical
  `gamedata.polygon(gd.resolve(gid))` → v4_fields date+opp → manifest.db) resolves **16/16** archived
  games. A DRYRUN of the current code on all 16 → **140 segment-games / 52,367 labels** (vs the buggy
  44 / 20,303). The polygon fix the previous session made is real; it just landed *after* the curve ran.
- **CORRECTED CURVE RE-LAUNCHED + CONFIRMED TRAINING** (2026-06-24 08:19): detached orchestrator
  (`G:\ballresearch\reference-label\orchestrator.py`, console log `orchestrator.console.log`) advancing N=1,2,4,
  8,16. N=1 verified: GPU 27–72% util, 1.7 GB VRAM, loss 0.012 @ step 2k. It reuses 4 cached crop dirs
  and decodes the other 12 games (~35 min/game) → a multi-hour autonomous job. **GPU was idle (4%) and
  AutoCam was NOT running** when launched — no contention; 10 GB/16 GB RAM free.
- **Trustworthy result so far (HARD/far split, human GT):** detector R15 ≈ **0.39 vs AutoCam 0.11** —
  the reference-label **beats AutoCam on hard/far balls** (this held across the buggy curve too; HARD GT is clean,
  92% in eval mask). The NORMAL collapse number from the old curve is **not interpretable** (4-game train
  + confounded GT).
- **NORMAL eval is confounded (must fix before believing any normal number):** the curve's NORMAL GT =
  AutoCam dets conf≥0.40 + viewport-x within 500 px, with **no Y / no on-field test** → **45% (128/283)
  off-field or outside the eroded eval band-mask**, capping the ceiling ~0.55 regardless of the model.
  A CPU-only `reeval_clean.py` (server scratch) re-scores with an on-field + in-band NORMAL GT
  to separate artifact from real weakness.
- **NORMAL-eval honesty FIX (2026-06-24, EXP-BALL-03):** confirmed the existing Spencerport human labels
  (`spc_clip1..5`, dense + continuous) are **FAR-ball GT**, not normal-play GT — vision-verified (every
  sampled label is a small far ball near the far touchline; y 104–604 of 2160). They already (correctly)
  feed the HARD split; there was NO human normal-play GT, so the NORMAL split had to fall back to the
  confounded AutoCam-derived proxy. Fix = **one new human pass**: built far-label set **`spc_normal1`
  (141 frames, Spencerport 9460–10020 — a near/mid-field active-play stretch in the eval window, in the
  clean gap between spc_clip3 and spc_clip4)** with the canonical `farlabel_clip.py`; served live at
  `https://trainer.goat-rattlesnake.ts.net/static/far-label.html?set=spc_normal1` (GET /api/far-label/
  spc_normal1 → 200, 141 frames). Wired `iter_run.py` + `reeval_clean.py` so the NORMAL split prefers
  human `spc_normal*` labels (HARD excludes `spc_normal*`), falling back to the AutoCam proxy only until
  labeled — so the running curve is NOT broken, and the moment Mark labels `spc_normal1` the next N (and
  any `reeval_clean.py` re-run) reports an honest NORMAL R15 with zero further code changes.
  **ACTION FOR MARK: label the 141 frames at the URL above** (click the ball / `N` not-visible / `O`
  out-of-play; ~141 clicks) to make the venue-diversity NORMAL number interpretable for the first time.

### What to check next (for the next session / Mark)
1. **Curve progress:** `Get-Content G:\ballresearch\reference-label\curve.jsonl` (rows append as each N finishes;
   N=2/4/8/16 build crops first so they take longer). Confirm each `iter_N{N}.log` shows
   `train roots (N games)` = the full count (NOT 4) — that's the bug's signature.
2. **Orchestrator alive:** `Get-CimInstance Win32_Process -Filter "Name='python.exe'"` | grep
   `orchestrator.py`. If dead, relaunch detached (see orchestrator.py header).
3. **Then answer the venue-diversity question honestly** (does NORMAL R15 rise with N on the *corrected*
   curve?) using `clean_eval.py`'s clean_normal split, and update EXP-BALL-02.
4. **GPU coordination:** the box is shared with AutoCam (DirectML/iGPU) + the pipeline. Curve uses CUDA;
   verify headroom before adding fleet jobs (16 GB RAM box has thrashed before).

---

## Prior focus: v4 ball detector (perspective-normalized, full-frame, no tiles)

**v4 is ADDITIVE — it does not replace v3.** The tile-based **v3** detector lineage
(`train_v3.py`, `training/train.py` + its `V3_*` config, the shared `manifest.py` knobs, and
their tests) is **fully maintained and unchanged**. v4 is the new perspective-normalized,
warped-full-frame strategy, added as new files only (`train_v4.py`, `data_prep/warped_pack.py`,
`experiments/io_benchmark.py`, `tests/test_warped_pack.py`). See DECISIONS.md (2026-06-15).

Branch: `feat/perspective-normalized-detector`. The full design + experiment findings are in
**`training/docs/PERSPECTIVE_NORMALIZED_DETECTOR.md`** (read it first — source of truth for the v4
architecture, warp levers, labeling plan, I/O design). This STATUS is the launchpad.

### CURRENT (2026-06-15 — HEATMAP pivot; supersedes the YOLO/I-O-gate plan below)
The bbox/YOLO approach FAILED the first honest eval — **12% far-recall vs AutoCam's 74%**
(center-distance vs Mark's human ground truth): a 3-8px ball is at/below the detector stride and
IoU-mAP is meaningless. **v4 is now a ball-center HEATMAP + multi-frame detector** (see DECISIONS
2026-06-15; external survey + the bbox & pretrained-zero-shot baselines archived on
`F:\archive\v4_detector\`). Runtime + training pipeline =
**dewarp (native-res field-band crop) → polygon-mask (human-verified polygon, far margin) →
3 consecutive grayscale frames → compact U-Net → center heatmap → peak.**
- Built + **smoke-verified end-to-end**: `training/models/heatmap_net.py`,
  `training/data_prep/heatmap_dataset.py`, `training/train_v4_heatmap.py`, `tests/test_heatmap.py`.
  Eval = center-distance far-recall vs AutoCam 74% (Irondequoit held out).
- **Blocked on human far-ball labels.** Far-label tool (annotation server `:8650`, Tailscale
  `trainer.goat-rattlesnake.ts.net`) was rebuilt **gap-centric** (conf≥0.5 trajectory → velocity-
  extrapolated "ball went far and got lost" frames): sets `heat_0527_segA/b/c/d` (~362 gap frames)
  await labels; `irondequoit` (162) = eval GT. Tool: pre-seeds AutoCam, `F` jumps gap-to-gap, arrow
  marker, full-height strips.
- Field polygons human-edited via the unified, **resolution-aware** `annotate.html` field editor
  (`/api/field-boundary` now serves the 7680×2160 v4 clips from `D:/training_data/v4_fields`).
- Edge budget: 90 min @ 20 fps in <24 h = 1.25 fps; the heatmap net runs far faster on CPU
  (ONNX/CoreML/TFLite). Optimize for accuracy, not speed.
### OVERNIGHT 2026-06-16 — trained + evaluated; full record in `V4_HEATMAP_EXPERIMENTS.md`
Mark labeled far balls on `heat_0527_segA` (62) + `_d` (8) + rejected 34 AutoCam FPs. Ran the heatmap
training/eval program on the 1060 (venv `G:\pipeline_work\fk\.venv`, `torch\lib` on PATH). Key outcomes:
- **Root-cause bug fixed (committed):** the field band was cropped at the ground far line with no upward
  margin → ~33% of very-far GT balls were cropped out (uncountable). Fixed: band built from the
  far-margin-expanded polygon (`heatmap_dataset.py`, default `far_margin=400`). Honest denominators now
  match AutoCam (all=162, veryfar=131).
- **Crop-eval (localization given a window): champion J (base24, aug2=blur+illum, wd5e-4) veryfar 0.78,
  recovers 64% of balls AutoCam missed** — beats AutoCam's 0.74 *on that task*. Big levers: band fix,
  human labels, photometric+blur augmentation.
- **⚠ Full-frame SEARCH eval (the real task, = how AutoCam's 0.74 is measured): J only 0.29 veryfar,
  false-fires on 76% of frames. We do NOT yet beat AutoCam on the real task.** The crop-eval overstated
  ~2.7× (tight window hides distractors). Diagnosis (false-fire overlays): the model fires on the
  player/line ADJACENT to the tiny far ball — fine ball-vs-distractor discrimination is the gap.
- Tried + FAILED: heavy random negative mining (8:1 destabilized focal training, worse). Tracking-mode
  eval (track_oracle 0.47) confirms it's discrimination, not search scope. Motion-channel test running.
- **Next levers (untried, ranked):** hard-negative mining (train on the actual false-fire crops),
  more training games (only 05-27 labeled), explicit motion, then the `target_width` SPEED sweep
  (native band = 0.08 fps CPU, ~16× over the 1.25 fps budget — `target_width` knob added, deferred until
  full-frame precision is real). Scratch engine/evals live on the server `G:\v4bench\` (not committed).
- The YOLO / I/O-benchmark / warped-shard plan below is **superseded** (kept for history).

### v4 session progress (2026-06-15)
- **I/O benchmark gate built** (the prerequisite — no long run before it passes):
  `data_prep/warped_pack.py` (pre-decoded warped-frame shards: writer/reader + torch Dataset +
  `ShardRotator`, two storage modes raw-memmap vs compressed) + `experiments/io_benchmark.py`
  (nvidia-smi sampler; data-only/compute-only/end-to-end throughput; bottleneck + ms/iter +
  time/epoch + 4070 extrapolation; sweeps `target_width`×workers×prefetch×storage). 11 unit tests.
- **`train_v4.py` scaffold**: warped entry, persistent workers (the `workers=0` fix), v4 config.
  Not run until the warped dataset writer (`data_prep/warped_dataset.py`) lands.
- **`target_width` is a swept speed/accuracy knob** (DECISIONS 2026-06-15): the 1280 warp default
  crushes far balls below AutoCam's resolution — sweep {3264,5120,7680}, pick the lowest that beats
  AutoCam on far balls; match train+infer resolution.
- **Benchmark sources confirmed** on F: — Reolink `heat__2026.05.27_vs_Chili_Vortex_away` (20 segs)
  + Dahua `flash__2024.05.01_vs_RNYFC_away`. Registry: **23 trainable Reolink games, all
  `labels=False`** (the labeling gate), + 42 dahua_segments + 8 dav_only.
- **Hardware plan**: diagnose bottlenecks/timing on the server GTX 1060, then fan training-config
  experiments across all 3 GPUs (server + jared-laptop RTX 4070 + FORTNITE-OP RTX 3060 Ti) via the
  pull-based work queue. Remote workers see only D: via SMB → serve shards from D:, stage to local SSD.
- **Next:** run the gate on the server, report GPU util.

### Done (field-outline filter — the prerequisite for v3)
The in-house **field_outline v2** keypoint model (ResNet18, 10 kpts, resolution-agnostic,
reference-labeled from the reference keypoint model) is trained, validated, exported, published,
and registered:
- Trained on the full reference-labeled corpus: **53 games (dahua 1092 + reolink 592 + other 41
  frames), 1725 trainable frames**, orientation read from the game registry (not detected).
  Test split 17.1px / 0.814 IoU; Reolink ≈ Dahua → no dilution from joint training.
- Exported + parity-checked vs reference model (`training/cli/export_field_outline.py --check`).
- Published as a FREE TTT model: GitHub release `field-outline-v2.0.0` on
  `mblakley/soccer-cam`, encrypted asset `field_outline-2.0.0.enc`
  (sha256 `058b287a8cf1786e87d7a3be3902ff0981f67049909ebf786f1d1d7fb10b167f`).
- Registered in TTT as seed data (`core.model_versions`, channel=stable, tier=free,
  master_key_id=mk_2026_06) — TTT PR #48 → `development` → applies to preview Supabase.
- **This is the field filter v3 must always use — never the full-frame fallback.** Source:
  `video_grouper/inference/field_detector.py`.

### Next: v3 ball detector — ordered plan (see PERSPECTIVE_NORMALIZED_DETECTOR.md §Rollout)
1. **I/O benchmark gate FIRST** — prove the GPU stays fed (>80% util) at an SSD-bounded
   working-set size before any long run. Our prior trainings were starved (GPU 0%): root
   cause was decode of oversized JPEGs + non-persistent DataLoader workers, NOT F: vs G:.
   Design: sequential shards (not random small files) + pre-decoded memmap packs as a
   bounded rolling working set on G: + double-buffer/prefetch next shard while training +
   persistent_workers/pin_memory/prefetch. The full corpus is 15 TB on F:; G: SSD is
   ~271 GB — it does NOT fit, so streaming is mandatory. No blind multi-hour runs.
2. **Reolink labeling loop (the gate — Reolink has ZERO ball labels):**
   a. Run the **reference ball detector** on each Reolink game → raw per-frame detections =
      baseline labels (it nails easy/near balls). Entry point `training/cli/run_ball_detector.py`
      (`--video --model --output [--labels-dir --segment-name]`). RE-adjacent: it runs in the
      F:/storage workspace, never the repo; only ball coordinates feed training. Decrypted
      reference ball ONNX: `\\DESKTOP-5L867J8\video\test\onnx_models\decrypted\` (= F:\test\...);
      `ball_detector_fp16_dec.onnx` also staged at `D:\detect_work`.
   b. Track + **far-ball mine** the velocity-gap heuristic
      (`training/data_prep/far_ball_miner.py` → `mine_far_ball_gaps` → `candidates_to_queue`
      → `write_queue_json`, queue compatible with `flywheel/priority_queue.py`). Validated on
      05-27: 173 far-moving-then-lost gaps ≈ 17.7 min/game of far-ball footage.
   c. **Web helper** presents the prioritized far-gap queue on the **warped** frames (far
      balls are bigger + uniform there) → human labels only the far balls the reference missed.
3. **Dahua labels:** reuse existing human-verified labels, map into warped coords via
   `field_warp.warp_points` — no re-labeling.
4. **ONE joint, camera-balanced training run** over all games (Dahua + Reolink) — NOT
   pretrain→fine-tune. The warp normalizes geometry; `compute_camera_weights` balances the
   2:1 game-count skew so Reolink (production) dominates the far-field gradient. v3 dataset
   knobs already landed in `training/data_prep/manifest.py` (`DEFAULT_EXCLUDE_ROWS=set()` so
   row 0/far field is INCLUDED, `FAR_POSITIVE_MULTIPLIER=4.0`, `compute_camera_weights`,
   `classify_camera`). Train entry point: `training/train_v3.py` (manifest.db + packs via
   ManifestTrainer; `--data dataset.yaml --model yolo26l.pt`). NOTE: `organize_dataset.py` /
   `smart_sampler.py` carry their own `DEFAULT_EXCLUDE_ROWS={0}` copies and `training/tasks/train.py`
   is a separate path — mirror the v3 knobs there if the production run uses them.
5. Evaluate recall **per game with a per-camera breakdown** (target: beat v2's 0.29 by a lot,
   and beat the reference tracker on far balls). Then swap the production `ball_detect` step
   (`video_grouper/pipeline/steps/ball_detect.py`) from tiled inference to the warped
   full-frame model.

### Landed v3 modules (this branch, unit-tested — 44 tests green)
- `training/data_prep/far_ball_miner.py` — velocity-gap far-ball miner + labeling queue writer.
- `training/data_prep/field_warp.py` — `build_field_warp` / `warp_frame` / `warp_points` /
  `unwarp_points` (anisotropic vertical warp + inverse LUT; round-trips sub-2px; 7680×2160 →
  ~0.08 MP single warped input vs 8.6 MP for the 21-tile path).
- v3 dataset/config in `training/data_prep/manifest.py` (knobs above) + `training/train_v3.py`.

## Server + access

GPU server **DESKTOP-5L867J8** (GTX 1060 6GB; CUDA visible from WinRM). Footage + CUDA are
local there — run training there, not on this dev box. Credential: CliXml at
`%LOCALAPPDATA%\credentials\desktop5l-training.xml` (user `DESKTOP-5L867J8\training`).
T:\ = `\\DESKTOP-5L867J8\video\test\`. Bash tool strips Windows backslashes — use `/c/...`.

### Processes (server + remote workers)

| Process | Machine | Port | What it does |
|---------|---------|------|-------------|
| PipelineAPI | Server | 8643 | FastAPI, sole SQLite accessor for registry + work queue |
| PipelineOrchestrator | Server | — | Populates work queues via API every 60s |
| PipelineWorker | Server | — | Pulls stage/tile/QA/review tasks |
| AnnotationServer | Server | 8642 | Human review UI (Tailscale: trainer.goat-rattlesnake.ts.net) |
| PipelineWorker | jared-laptop | — | Tile/label/train (RTX 4070, CUDA) |
| PipelineWorker | FORTNITE-OP | — | Label/tile (RTX 3060 Ti), yields for games |

**Restart server services:** `powershell -ExecutionPolicy Bypass -File training\pipeline\install_service.ps1`
**Deploy remote worker:** `powershell -ExecutionPolicy Bypass -File training\worker\deploy_worker.ps1 -Machine laptop|fortnite`

## Storage architecture

```
F: (USB, 15TB)   — PERMANENT archive. Original videos (F:\Heat_2012s, F:\Flash_2013s),
                   pack files (F:/training_data/tile_packs/{game_id}/*.pack). Server only.
                   F:\test\onnx_models\decrypted\ = reference detector ONNX (RE-adjacent).
D: (HDD, ~1.8TB) — SERVING (SMB-shared \\192.168.86.152\training). manifest.db per game,
                   staged packs (restored from F: on demand), review packets, deploy files.
G: (SSD, ~271GB) — PROCESSING (local). registry.db, work_queue.db, per-game work dirs.
                   The v3 rolling working set lives here — it CANNOT hold the full corpus.
```

**Pack lifecycle:** create on G: → push to D: (manifest pack_file = D: path) → archive to F:
→ clean D: → `server_packs()` auto-restores F:→D: on demand. Remote workers see D: via SMB only.

## Registry (rebuilt 2026-06-14)

`game_registry.json` rebuilt via `python -m training.data_prep.game_registry` (scans F: team
archives; not hand-edited). **102 entries / 73 trainable / 23 reolink_segments** (all trainable;
≈18 substantial 13–25-segment games + ~4 one-segment fragments). Reolink games already archived
to `F:\Heat_2012s\2026.05.*` (→ `heat__`) and `F:\Flash_2013s\2026.05.*` (→ `flash__`) — no
ingest needed. Orientation comes from the registry (`UPSIDE_DOWN_GAMES` in game_registry.py),
NOT detection (auto-detect proven unreliable). 12 trainable games are upside_down (2024-2025
Dahua); all Reolink are right_side_up.

## Key commands

```bash
uv run python -m training.pipeline status      # pipeline state
uv run python -m training.pipeline games        # game list
uv run python -m training.pipeline events       # last 6h event log
uv run python -m training.pipeline enqueue tile --game GAME_ID --priority 30
```
