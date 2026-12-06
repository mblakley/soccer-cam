# Labeling Log

Mark's clicks are the scarcest resource in the system (DECISIONS 2026-07-23 (e)). Every
batch: what was asked, est. vs actual clicks, and WHAT IT DECIDED. Future asks are ranked
on this exchange-rate evidence.

| date | batch | ~clicks | consumer | what it decided |
|---|---|---|---|---|
| ≤07-18 | spc_* far-label sets (SPC held-out GT) | ~1,800 rows | detector G1 evals since EXP-BALL-46 | every detector verdict 46→69; frozen as benchmark v1 |
| ≤07-19 | wind gust sets (seg7/11) + windy Fairport | ~380 | EXP-BALL-57/63 wind arc | stabilization = opt-in no-op at moderate wind; tail test |
| 07-19 | spc/fair_viewport_worst (700+706 views) | ~1,400 views (interp-assisted) | EXP-BALL-62 viewport benchmark | the PRODUCT metric; we crush the app's framing; frozen v1 |
| 07-22 | field-polygon confirms (39 games, field editor) | ~39 confirms + drags | geometry-conditioned detector (EXP-BALL-66→) | clean polygon store; geometry descriptor; distance policy |
| 07-23 | **Pittsford Dahua viewport sets** (div-sampled 500 + cold-audit 60) | 560 views in ~18 min (154 shortcut confirmations, hand-placed ~406) | Phase 2 verdict: the ONLY human-GT cross-camera read + seed-miss correction | labeled same evening as READY; cold audit: the reference aim was confirmed on 50/60 random active frames → it is a credible Dahua reference; extension delta (blind arm-disagreement frames) still pending |
| 12-04 | **clean-label review** (`*__cleanlink_play`, 17 games: 360 far linked labels + 26 near/mid cold audit; in-play halves only, whole-frame view) | est. ~380 verdicts / ~30 min; actual 386 verdicts, ~59 active min (median 4.6 s/item, 163 min wall), ~300 hand-placed clicks, 0 decoys. Plus 16 on a superseded queue (10 were pre-kickoff dead balls → phase filter added) | far labels for the clean-label training set (open-model hints + person confirms) | far hints were right on 205/360 (57%, within 30 px); 119 corrected (104 moved >150 px = hint on another object), 36 no ball / out of play / obscured. Cold audit: auto near/mid held on only 17/26 (65%) — the auto-accepted bands do NOT hold up as assumed (probe said 27/28) |
| 12-04 | **clean-label near/mid review** (`*__cleanlink_nearmid`, 17 games: every near/mid linked label not yet judged — 127 near + 48 mid) | est. 175 verdicts / ~14 min; actual 175 verdicts, ~16 active min (median 3.4 s/item, 28 min wall), 0 decoys | removes the last unreviewed machine labels: the training set is now all person-confirmed (512 labels, 17 games) | mid holds (45/48 = 94%; with the cold audit 51/54); near does NOT (71/127 = 56%; 45 corrected, 43 of them by >150 px = hint on another object). Whole games fail: Hilton near 0/29, Pittsford 06.01 near 0/12. Unreviewed near labels must never train |
| pending | event-spreading tail queues (30–50 fr × 6–8 games) | est. 250–400 | per-game noise bands + eval event tripling | — |
| deferred | aerial | 0 | none — no aerial experiment exists | — |
