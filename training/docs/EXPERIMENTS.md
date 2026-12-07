# Experiment Log

Each experiment has: hypothesis, method, result, conclusion. Failures are as valuable as successes.

---

## EXP-DEV-2: what a customer install runs ball detection on, and what each GPU runtime would cost (2026-12-04)

**Question:** with the onnxruntime the Windows installer ships, where does `ball_detect` run on a
customer PC, and what would each way of shipping a GPU runtime cost (installer size, speed)?
EXP-DEV-1 (branch `experiment/clean-ball-labels`) measured the candidate detectors per device;
this experiment measures the shipped runtime.

**What ships.** Unpacked `SoccerCamSetup.exe` from the CI build of main (run 47427024284,
`7z x`). `_internal/onnxruntime/capi/` contains onnxruntime 1.24.4 with:
- `onnxruntime.dll` 15 MB;
- `onnxruntime_providers_cuda.dll` 313 MB;
- `onnxruntime_providers_tensorrt.dll` 1 MB.

It has no CUDA runtime, cuBLAS, cuFFT or cuDNN DLLs, and no `DirectML.dll`. In a venv with only
the product's dependencies (the same DLL set), creating a session with
`["CUDAExecutionProvider", "CPUExecutionProvider"]` logs
`onnxruntime_providers_cuda.dll ... depends on "cublasLt64_12.dll" which is missing` and returns
`get_providers() == ["CPUExecutionProvider"]`. That held on this laptop (Iris Xe, no NVIDIA) and on
the GPU server (GTX 1060, driver 566.14, no CUDA on PATH).

**Real runs of the product step.** Clip: 200 frames of 8K Reolink footage (the
`tiny__h1.mp4` smoke clip, Spencerport away game), stride 4 = 50 detected frames, hn4 heatmap
model, the game's human-set polygon, `ball_detect` with `model_path` and `device="cuda:0"`.
The step ran through this inline driver (not committed):

```python
# python drive.py CLIP MODEL GAME_JSON WORK_DIR cuda:0
import asyncio, json, sys
from pathlib import Path
from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.ball_detect import BallDetectStep, BallDetectStepConfig
clip, model, game_json, work, device = sys.argv[1:6]; work = Path(work); work.mkdir()
(work / "field.json").write_text(json.dumps({"polygon": json.load(open(game_json))["field_polygon"]}))
alerts = []
async def notify(title, msg): alerts.append(title); return True
async def main():
    m = PipelineManifest.load_or_init(work, clip, str(work / "out.mp4"))
    m.put("field_polygon_path", str(work / "field.json"))
    ctx = StepContext(group_dir=work, team_name=None, storage_path=work, notify=notify)
    await BallDetectStep(BallDetectStepConfig(model_path=model, device=device)).run(m, ctx)
asyncio.run(main())
print(json.load(open(work / "detections.json"))["model"]["execution"], alerts)
```

| case | environment | placement | s per detected frame |
|---|---|---|---|
| GPU OK, CUDA | GTX 1060 server, product venv, `torch\lib` (CUDA 12.6, cuDNN 9.10) prepended to PATH; GPU shared at 100% with another job | 156 nodes on CUDA, no alert | 2.37 |
| GPU OK, DirectML | i7-1270P laptop, Iris Xe, product deps + onnxruntime-directml 1.24.4 | 96 nodes on DirectML, no alert | 4.9 |
| as installed | GTX 1060 server, no CUDA DLLs on PATH (ball-gate smoke run via `run_pipeline_chain`, same clip and model; CPU i5-7600K) | CUDA dropped, CPU | 8.7 |
| as installed | i7-1270P laptop, product venv | CUDA dropped; 136 nodes on CPU, 72 of them Conv/ConvTranspose | 26.2 (26.8 in a first run) |

As installed, the NTFY alert and the dashboard record were written at the first detected frame
(23 s into the run).

**Per-tile model time on the GTX 1060.** One 3x1552x2560 tile (the product's tile size on an 8K
band), 2 warm-up runs then the median of 8, GPU shared at 100% with another job:

```python
import sys, time, numpy as np, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1], providers=[sys.argv[2], "CPUExecutionProvider"])
x = np.random.rand(1, 3, 1552, 2560).astype(np.float32); n = s.get_inputs()[0].name
for _ in range(2): s.run(None, {n: x})
ts = [(t := time.perf_counter(), s.run(None, {n: x}), time.perf_counter() - t)[2] for _ in range(8)]
print(s.get_providers(), np.median(ts))
```

| provider | venv | s per tile |
|---|---|---|
| CUDA | product venv + `torch\lib` on PATH | 0.286 |
| DirectML | onnxruntime-directml 1.24.4 + numpy | 0.487 |
| CPU (i5-7600K) | product venv | 2.436 |

**Package sizes** (Windows wheels for cp313, DLLs only):
- CUDA bundle, 1.91 GB uncompressed:
  - nvidia-cublas-cu12 12.9.2.10: 772 MB (cublasLt64_12 669 MB);
  - nvidia-cudnn-cu12 9.5.1.17: 849 MB;
  - nvidia-cufft-cu12 11.4.1.4: 287 MB;
  - nvidia-cuda-runtime-cu12 12.9.79: 1 MB.
- The same CUDA DLLs compressed: 1.32 GB with deflate (as stored in the wheels), 931 MB with
  `7z -m0=lzma2 -mx=5 -md=64m`.
- onnxruntime-directml 1.24.4: 66 MB of DLLs, including DirectML.dll at 19 MB.
- openvino 2026.5.0: 236 MB (83 MB deflated).
- onnxruntime-openvino 1.24.1: 35 MB.

**Conclusion.** Every customer install runs ball detection on the CPU. On the same machine
that is 3.7x slower than CUDA (GTX 1060 server: 8.7 against 2.37 s per detected frame) and 5.3x
slower than DirectML (Iris Xe laptop: 26.2 against 4.9). DirectML ran the product step with its
default 2560-wide tiles on the Iris Xe: 4.9 s per detected frame, against 7.67 s at 1024-wide tiles
in EXP-DEV-1. On the 1060 DirectML takes 1.7x CUDA's time per tile and is still 5x faster than
the CPU. The options and their trade-offs are the pending DECISIONS entry of 2026-12-04.

---

## EXP-FO-01: field outline v3 trained on human-set polygons only, with no-field frames — beats v2 on every held-out placement (2026-12-03)

**Question:** can the field-outline model be trained from Mark's hand-set field polygons alone,
with no model's output anywhere in the labels, and match or beat v2 on placements neither model
trained on?

**Label lineage (checked from the data).** v2's 2,278 training labels were all labels from a
reference model, generated 2026-06-14; none of the human polygons were used. The human polygons
are the 10-point `field_polygon` in each game's `game.json` with source `human` (38 outlines set
in April 2026) or `human_field_edit` (39 saves from the field editor, July 2026). Some editor
saves started from an automatic outline, which Mark then corrected by hand; where the starting
outline was recorded, every point had been moved. The saved polygon is what is used here.

**Data.** `training.cli.generate_field_outline_labels` reads those polygons from the registry's
games. It excludes `camera__` recordings, registry-excluded games, processed (not raw) video,
polygons noted as excluded, and anything that is not exactly 10 points. 60 games remain. 30
frames are sampled per game. Frames whose camera pose differs from the game's typical frame
(setup and teardown: walls, a car, a re-aimed camera) are dropped by a gradient-similarity check
(similarity to the medoid frame < 0.6), which removed 57 frames. That leaves 1,743 field frames.
Labels are the polygon's 10 points with a per-point score of 1 inside the frame and 0 outside.

**No-field frames.** The first v3 run (no-field frames absent) passed the runtime gate on every
frame from recordings with no pitch in view (rooms, walls), where v2 passed none. So 16 frames
were sampled from each of 13 recordings with no pitch in view, all scores 0. Two samples of a
one-second clip got the same file name, so 207 distinct frames were written. Every one was checked
on contact sheets. 22 were rejected and moved aside with reasons
(`review_rejected/rejected.json` in the dataset): 16 (8 each) from two recordings that show a real
outdoor game, 4 showing an indoor futsal court, and 2 with a TV showing a match. That leaves 185
no-field frames. (The label builder now gives such same-second samples distinct names.)

**Split.** Placements are clustered by team and venue only (`--no-iou-merge`; IoU merging chained
unrelated venues into one 622-frame test set). Test: 6 field placements v2 never trained on
(heat Chili 2024-06-20, heat Chili Vortex 2026-05-27, heat Irondequoit 2026-06-04, flash RNYFC
MLS Next 2024-10-04, flash Hershey 2024-05-25, flash Saratoga 2025-05-03) plus 2 no-field
recordings. Train 1,554 / val 165 / test 209 frames (177 field + 32 no-field).

**Training.** ResNet18 from torchvision's ImageNet weights; v2 not used for weights or labels.
100 epochs max, patience 15. The checkpoint is chosen by the fewest no-field gate passes on
validation, then the lowest pixel error. Best epoch 29 of 44.

**Result** (held-out test, `training.cli.eval_field_outline`; JSON: `F:/training_checkpoints/field_outline/v3/run_field_outline_v3_neg/eval_heldout.json`,
the exported ONNX in `eval_heldout_onnx.json`; the first run in `.../run_field_outline_v3_without_no_field/eval_heldout.json`):

| model | px mean | px median | px p95 | IoU | IoU ≥ 0.90 | gate pass (field) | gate pass (no field) |
|---|---|---|---|---|---|---|---|
| **v3 (with no-field frames)** | **19.2** | **16.5** | **40.8** | **0.897** | **0.66** | **1.00** | **0.00** |
| v3 without no-field frames | 23.6 | 22.0 | 45.3 | 0.876 | 0.35 | 1.00 | 1.00 |
| v2 | 54.2 | 25.0 | 192.8 | 0.814 | 0.00 | 0.69 | 0.00 |

Pixel error is in 768x384 model space over points inside the frame; the gate is at least 6 of
10 points scoring ≥ 0.5. v3 has the lowest pixel error on all 6 field placements (13.1–23.5 px
against v2's 44.2–69.2). Its IoU is above v2's on all six and within 0.015 of the first v3 run on
the two where that run is higher. v2's error is concentrated on near-sideline points 1 and 3
(190 and 165 px): it places them close to the corners, so its near edge cuts across the field.
v2's gate fails on most Saratoga and RNYFC frames.

The exported ONNX keeps v2's interface (fp16 input `[1,3,384,768]`, `keypoints [1,10,2]`,
`scores [1,10]`). It passes `export_field_outline --check`: the signature, the drop-in through
`field_detector` on 20 frames, and parity with the checkpoint at 0.24 px maximum. Its held-out
numbers equal the checkpoint's.

**Conclusion:** v3 replaces v2. Human-set polygons are enough, and frames with no pitch are what
teach the gate to refuse a frame without a field.

## EXP-GATE-SPC-CHECK: is B's first gate score (Spencerport 61/176 = 0.347) real? (2026-12-06)

Information only: the score came from the pre-round-7 gate_score (server gate repo e30c64a0) and
nothing below was tuned on, or will feed back into, any gate truth set. Read-only runs on the
existing chain outputs; per-frame data kept with the steward's run notes, not in the repo.

**Scorer.** No error. Clicks and the output outline are both in source pixels (7680x2160,
rotation 0); in/out recomputed with the scorer's own code matched the score file on 9/9 drawn
frames; detection candidates near the clicks peak within +-3 frames of the expected global->local
mapping (g - g_offset, the renderer's own indexing) and fall to about a third at shifts of 32-200;
the "out" frames really show the camera elsewhere.

**Where the 115 misses come from.**

| Class (definition) | Frames |
|---|---|
| Selection: a candidate within 60 px of the click, trajectory more than 150 px away | 87 |
| Detection: no candidate within 60 px of the click | 28 |
| Planning: trajectory on the ball, camera elsewhere | 0 |

The selection misses are not teleports. Over the 1 s before each miss, the selected track's
fastest per-frame step has a median of 0.07 m per source frame. Only 3 exceed 1.5 m per frame
(none exceed the tracker's 2.5). No stride-4 step is over 30 m, and no re-acquisition jumps more
than 60 m. Instead the track sits on a near-static object a median 86.6 m from the ball
(p25 68.9 m). Player positions are not in the chain outputs, so distance from the players was not
measured.

**The field polygon as an in-field test.** 80 of the 176 scored ball clicks lie outside the
game.json field polygon (47 by more than 30 px). Drawn on the frames, the polygon is aligned:
its near corners sit on the corner flags and the camera does not move. Mark's reading of these
frames: the ball is outside the outline because it was kicked out of bounds (beyond the far
touchline near the trees, or past an end line), and he labelled it "ball". The steward's first
reading, that the straight-edged polygon was too tight at the goals, was wrong.

So the ball is out of bounds on a large share of sampled frames. A hard in-field rule on
selection would drop the real ball whenever it leaves the field. Of the 87 selection misses,
the selected point was outside the polygon on 65 (and on 23 of the 61 in-frames). That count
alone does not separate a distractor from an out-of-bounds ball.

**Constraints in the shipped selection stack** (ball_select + ball_tracker; behaviour identical
at e30c64a0 and current main):

- Learned selector with an `infield` signed-distance feature.
- Out-of-bounds pin `oob_w=2.0`. The hard off-field gate `offfield_gate` is off.
- Speed-priced transitions: `ball_vmax_mpf=2.5` plus depth noise; hops beyond 3x are forbidden.
- `static_w=2.0` static-persistence penalty and the aerial bridge.
- Re-acquisition: soft cost beyond 6 m, hard cap 60 m.
- Kalman smoother.
- The player-density prior (`action_density_prior`) exists but is not wired into `ball_select`.
- The planner has no in-field or speed rule of its own.

**Render finding (separate from the gate metric; customers see it).** The product renderer's own
warp (`render._warp_frame`, cv2 backend, set up as `_render_video` does) shows black wedges where
the view leaves the panorama. On frames 79379, 78367 and 4411 they cover 22%, 18% and 20% of the
output. Over every 50th frame of both halves (818 each):

| Black share of the output | Frames |
|---|---|
| median | 16-17% |
| more than 1% | 91% |
| more than 10% | 65-68% |
| more than 25% | 7% |

Cause: the yaw limits (field lateral extent plus 8 degrees, clamped to half the source HFOV)
reach +-90 degrees here, and at large yaw the cylindrical view's corners map outside the source.
The planner's command x is outside 0..7680 on 4727 (h1) and 2221 (h2) frames. Not fixed here; it
needs its own change with a comparison video.

## EXP-PROV-4: did arm A or B train on a negative a model placed? (2026-12-06)

**Rule (DECISIONS 2026-12-05):** no model is trained on another model's outputs; a fast model is
trained on human labels only (hints from a model are allowed only when a person confirms them).

**Why.** The Review gate (round 5) found that `build_human_crops` made every non-`ball` verdict a
negative crop. That included `none` (only decoys marked, the game ball unjudged) and `obscured`
(the ball hidden but present at the point). With no point from the person, the crop was centred
on the manifest's AutoCam hint, so a model's output chose a CLEAN training target. Did any such
negative reach the two pre-ruling arms?

**Method.** Read the code that made each arm's negatives, then checked the data read-only on the
server against it:
- arm A: `cleanlab/crops_link/index_v1.json`, the version its checkpoint records;
- B: `cleanlab/tiles_link` train and valid COCO files, with the jpg count on disk.

**How each arm's negatives are made.**
- Hint-centred negatives come only from `build_human_crops`, and only as `human_*` items.
- A (`heatmap_dataset.py:377-390`): `neg{k}` crops at a random in-field position, emitted only on
  a frame where a person's ball positive was emitted, at least 0.6 crop from that point.
- B (`detr_arms.py:364-374`): one empty tile per positive frame at a random position in the
  field band, at least 40 px clear of the person's ball.
- The linker (`clean_label_proposals.apply_verdicts`, `:1738-1739`): `none`, `obscured`,
  out-of-play and decoy-only verdicts remove a frame's label. None becomes a target.

**Result.**

| Arm | Items | Model-placed negatives |
|---|---|---|
| A, `crops_link` v1 | 2,817 `pos` + 1,945 `neg0`; **0 `human_*`**. All 1,945 negatives on a frame with a positive in the same game | **0** |
| B, `tiles_link` train | 5,170 images = 2,585 annotated + 2,585 empty; every empty tile on a frame with an annotated tile | **0** |
| B, `tiles_link` valid | 832 = 416 + 416, all Cleveland Force; same | **0** |

A's negatives by game (train unless noted):

| Game | Negatives |
|---|---|
| Lakefront 06.07 | 380 |
| Chili Vortex 05.27 | 361 |
| Pittsford 05.07 | 342 |
| Cleveland Force (val) | 276 |
| Fairport 05.30 | 131 |
| BU15 | 118 |
| Pittsford 06.01 | 62 |
| Cuyahoga, Upper 90 | 47 each |
| W NY Flash | 44 |
| Fairport 05.28 | 43 |
| Lakefront 06.10 | 40 |
| Irondequoit, Hilton | 20 each |
| Chili 2024 | 7 |
| RNYFC | 4 |
| NY Rush | 3 |

**Verdict.** Neither A's nor B's training used a negative a model placed. Every negative in both
is a random background location on a frame a person labelled with a ball, kept clear of that
ball. The A and B verdicts (EXP-PROV-1, EXP-PROV-3) stand.

**Fix (same day).**
- `build_human_crops` never reads a hint.
- A negative is made only from `not_visible`: no game ball visible in the frame. It is centred
  on the person's point if given, otherwise on a random point inside the field polygon.
- `none`, `obscured`, `out_of_play` and a `ball` with no point are skipped and counted in the
  round's record (`verdicts_skipped_per_action`). `out_of_play` is skipped too: during a
  stoppage the ball can lie on the field, so the verdict does not assert an empty crop.
- **Stores affected:** any store holding `human_*` items built before this fix, e.g. hn4's
  `crops_reolink`, which is already not clean (DECISIONS 2026-12-05 (b)).

---

## EXP-PROV-3: the reference tool's rows inside the canonical ball_labels.jsonl (2026-12-06, overnight)

**Rule (DECISIONS 2026-12-05):** no model is trained on another model's outputs; a fast model is
trained on human labels only (hints from a model are allowed only when a person confirms them).

**Why.** The archived overnight selector recipes appended far-label clicks to `ball_labels.jsonl`
as `src: "human"` with an integer `ts`, with no source check (Review gate, round 3). The far-label
sets hold reference-tool rows (EXP-PROV-2). Did any land in the canonical store disguised as a
person's?

**Method.** Read-only on the server: every game in `F:/training_data/game_registry.json` with a
`ball_labels.jsonl`. Each row carrying a `set` was matched back to that set's `labels.json` row,
to get the set row's `source`:
- by verdict time (`ts` == `submitted_at`) for ISO rows;
- otherwise by action and point within 0.5 px, or, for rows with no point, by the frame through
  game.json offsets.

**Result.**

| Rows | Count | What they are |
|---|---|---|
| Integer `ts`, `src: "human"` (the recipes' rows: ts 2026-07-11, 07-12 and 07-30) | 816 | All a person's verdict. 778 match a `source: "human"` set row by point; the 38 with no point match one by frame. **0 reference rows disguised as human.** |
| Integer `ts` 1783890969, set no longer exists | 21 | The 21 bulk-ts entries already on the exclusion list |
| ISO `ts`, `src: "human"`, matched by time | 5,170 | All `source: "human"` |
| ISO `ts`, set no longer exists | 24 | 21 are on the exclusion list. The other 3 (Spencerport 05.31, set `__disagree`, gone) are **traceable**: each has an identical twin row (seg/f, point, verdict time to the microsecond) under a surviving set, and that set's `labels.json` holds the verdict as `source: "human"`: `spc_lastwindows_spans` (not_visible 07-09T12:53:23.557, ball 07-09T12:34:37.815) and `spc_true_agree_spans` (ball 07-06T20:35:41.229). Not listed: a listed verdict time would also drop the surviving twins. |
| **`src: "autocam"`, `ts: null`** | **549** | The reference tool's positions, saved by the labeller from its hints and honestly marked. Cleveland 104 (`__seg12` 91, `__seg4` 13), Pittsford 05.07 179 (`__seg14` 28, `__seg4` 151), Chili 170 (`heat_0527_b/c/d/segA`), Spencerport 82 (`__seg3`, held out), Fairport 06.06 2, Lakefront 06.07 12. They sit among people's June–July rows, before the recipes ran. |

The census also met 12 rows with no `src` and no `ts`: line 0 of each of the 12 files, the
`{"_meta": {"schema": "ball_labels/1", ...}}` header. Nothing a person or a model made;
`load_human_labels` skips `_meta` rows before any check.

**Where the 549 reached.** `load_human_labels` dropped them only when a caller passed
`src="human"`; a caller that left `src` out read them as a person's labels.

| Consumer | `src` | Reached? |
|---|---|---|
| B's training data (`--human-src human`, EXP-PROV-1's 2,073 + 416 human-GT targets) | human | **No** |
| Arm A's `crops_link` (same selection as B) | human | **No** |
| The gate's human-only selector labels (`gate/selA/*_humanonly.json`, `human_only: true`) and EXP-BALL-81's planned set (`--human-only`) | human | **No** |
| `eval_detector` truth, `tile_policy_sim`, `tile_runtime_bench`, `roi_tracking_sim` | human | **No** |
| The gate's truth sets (`*__render_gate_truth`) | own sets, no labels yet | **No** |
| Selector labels v6, v7, v8, v8base and `*_full` (`G:\ballresearch\selector`, July; all `human_only` null) | none | **Yes:** up to 467 rows in five training games could be gold (weight 20). Exact count not computed. The v7 selector is the gate's `V7` (B, champion, C and B_cal arms, information only). |
| `build_viewport_benchmark` (human tier), `replay_fullgame`, `render_camera_path`, `validate_tracker`, `mine_hard_negatives`, `mine_static_distractors`, `gt_near_far`, `build_far_label_queue`, `build_viewport_label_queue` | none | Yes, as truth or labels wherever they ran on those games |

**Past numbers flagged (Orchestrator).** Viewport-benchmark "human tier" results (LABELING_LOG
2026-07-19, the frozen v1 benchmark) and any `replay_fullgame` scores on the five games above
(and Spencerport) may have counted reference-tool rows as a person's labels. They are flagged
for recompute, not trusted as they stand.

**Fix.** `load_human_labels` now drops every row whose `src` is not `human`, whatever the caller
passes, logged `NOT A PERSON'S LABEL` and counted per game
(`non_human_label_rows_dropped_per_game`). Any other `src` argument is refused. No list entry is
needed: the rows are dropped by their recorded provenance, and F: is not edited.

**Conclusion.** B: unaffected (its human GT was read with `src="human"`). A: unaffected (same).
The v6/v7/v8 selectors, already not clean end to end, also trained on reference rows as gold.

**Correction (same night):** a first version of this entry called the 3 Spencerport rows
untraceable, and the Orchestrator asked to list them. Checking their twins showed every one is
a surviving person's verdict, so they stay off the list (Orchestrator informed).

**Addendum (2026-12-06): how many listed targets the two pre-ruling arms trained on.** Mark's
ruling keeps the excluded targets in models trained before it, and excludes them from all
future training (DECISIONS 2026-12-05). This count lets the gate report state the exposure next
to each verdict. It was taken read-only on the server, against the committed list (42 entries,
sha256 `97e277e9c9ae330e…`).

- **What the list holds.** 40 ball rows and 2 `not_visible` rows. The 40 ball rows are **20
  clicks**: each click was saved twice at the identical point, once with the bulk `ts`
  1783890969 on frame f and once as the verdict on frame f+1 or f+2. That is the list's
  "22 rows B trained on + 18 rows sharing a frame with a surviving set's row" (EXP-PROV-1
  counted the 22 rows with no surviving set; the 18 others traced to one). By game: Cleveland
  Force 05.09 11 clicks, Fairport 05.30 7, Pittsford 05.07 (18.28) 1, Irondequoit 06.04 1.
- **B** (`cleanlab/tiles_link`): an annotation counts when its ball centre (tile origin from
  the file name + box centre) is on a listed row's frame and within 1 px (the list's
  `match_px`) of its point.
- **Arm A** (`cleanlab/crops_link`, `index_v1.json`, the version its checkpoint records): a
  crop file names its game and frame but not its origin, so a positive crop counts when it is
  on a listed ball row's frame. Those frames hold no other ball target: every other person row
  on a listed frame is a copy of the same click.

| Game | Listed clicks (rows) | B train | B valid | A train | A val |
|---|---|---|---|---|---|
| Cleveland Force 05.09 (validation game) | 11 (22) | 0 | 11 clicks (22 annotations) | 0 | 9 clicks (18 crops) |
| Fairport 05.30 | 7 (14) | 7 clicks (14) | 0 | 7 clicks (14) | 0 |
| Pittsford 05.07 (18.28) | 1 (2) | 1 (2) | 0 | 1 (2) | 0 |
| Irondequoit 06.04 | 1 (2) | 1 (2) | 0 | 1 (2) | 0 |
| **Total** | **20 (40)** | **9 clicks (18)** | **11 clicks (22)** | **9 clicks (18)** | **9 clicks (18)** |

- **Train vs validation.** Training weights were fit on 9 listed clicks in each arm: B's 2,585
  train annotations hold 18 of them, and A's 4,098 train crops hold 18. The Cleveland clicks are
  in validation only, which picks the checkpoint (B: RF-DETR's best-EMA checkpoint on `valid`;
  A: best validation recall with patience, `train_v4_heatmap.py:550-683`) and fits no weights.
  B's `test` split is a copy of `valid`.
- A's 2 missing Cleveland clicks (global frames 52184/52186 and 91424/91426) have no crop in
  the store. The store records 28 Cleveland positives skipped by the detection mask
  (`masked_positives_skipped`); this count does not show which reason applies to these two.
- Neither arm has a tile or crop on the 2 listed `not_visible` frames.
- **Gate games:** none of the four is a gate game (Spencerport 05.31, Niagara Falls 07.12,
  Chili Vortex 07.06), so the gate's truth never scores a listed click.

**Reading.** Both arms are exposed to the same 9 listed clicks in training (Fairport 7,
Pittsford 1, Irondequoit 1). B also selected its checkpoint on 11 listed clicks, and A on 9.
Under Mark's ruling both are compliant as trained. Every later build drops all 20 clicks and
the 2 `not_visible` rows.

---

## EXP-PROV-2: did the reference tool's rows in far-label sets reach any heatmap checkpoint? (2026-12-05, overnight)

**Rule (DECISIONS 2026-12-05):** no model is trained on another model's outputs; a fast model is
trained on human labels only (hints from a model are allowed only when a person confirms them).

**Why.** `train_v4_heatmap._ball_labels` takes every positioned `ball` click of a far-label set,
whatever its `source`. On the 133 sets copied from `D:\training_data\far_label`, 12 sets it would
read hold `source: "autocam"` ball rows: positions from the reference tool, with no
`submitted_at`, on frames no person reviewed. Those sets are:
- Cleveland `__seg12` 91, `__seg4` 13;
- `heat_0527_b` 27, `_c` 44, `_d` 84, `_segA` 15;
- Pittsford 05.07 `__seg14` 28, `__seg4` 151;
- Fairport 06.06 `__seg8` 2;
- Lakefront 06.07 `__seg12` 8, `__seg4` 4.

Spencerport `__seg3` (82) is held out. Example: Pittsford `__seg4` has 151 reference rows and 29
human rows, with no frame in common. `irondequoit` has 177 rows with no `source`.

**Method.** Read-only on the server (gate scripts, checkpoint metadata, store indexes).
- `train_v4_heatmap` reads far-label sets only when it builds a store (`--rebuild`, or no
  `index.json`), through `assemble_games`. That function names each game after its set directory,
  so its crops would be named `<set>_f<frame>_…`.
- Every heatmap store index on G:, D: and F: was scanned (about 80 files, every version) for
  crops named after a set.
- `build_human_crops` names its crops `human_<set>…` and keeps only `source == "human"` rows
  (`build_human_crops.py:87`). That filter has been there since the file's first commit
  (fd89bdf5, 2026-07-02).

**Result: 0 reference rows from far-label sets reached any checkpoint.** No store has a crop named
after a set; the only set-named crops are `human_*`, built through the source filter.

| Checkpoint | Trainer and inputs | Set rows that reached training | Verdict |
|---|---|---|---|
| Arm A, `cleanlab/arms/A_heatmap/best.pt` (the gate's `CKPT["A"]`, `gate_run.py:28`) | `train_v4_heatmap --out crops_link` (`chain2.ps1:136`). The checkpoint records store `crops_link`, index v1, sha `253f6c8a…`. The store was built by the reference-label store builder (`build_reference_label_dataset` under its old module name) with `--human-src human --direct-labels` (`chain2.ps1:88`) from `dets_link_k1b6s15m0.7g15_reviewed` (`link --verdicts`, `:80`): B's inputs. 4,762 crops, all named after the 17 canonical games. | 0 | Not affected. A_selA is as selectable as before this finding. |
| hn4, `runs\hm_reolink_hn4\best.pt` in the server's research tree (champion, shipped) | `crops_reolink` (EXPERIMENTS hn4 entry). Every version of that store holds about 5,000 reference-tool crops per game, plus `human_*` and `gtneg_*` crops; none is named after a set. | 0 | Not affected by this path. It already fails the rule through its reference-tool store, so it is scored for information only (DECISIONS 2026-12-05 (b)). |
| MASK-1 control and M1 (`mask1/crops_control`, `crops_M1`; queue 051, held) | Arm A's recipe (`mask1_common.ps1`: same `--human-src human --direct-labels` selection over the reviewed linked labels). `train_v4_heatmap --out crops_<arm>` on existing stores (`051`), so there is no set read. | 0 | Not affected. |
| Every other heatmap store on G:/D:/F: (`crops_reolink*`, `cur_store`, `stab_store`, `mg_*`, `safe_geo_store`, `crops_humanonly`, …) | Scanned | 0 set-named crops | Not affected by this path. They are reference-tool stores, with the provenance they already had. |

**Conclusion.** The hazard was latent: any new store built by `train_v4_heatmap`
(`assemble_games`) would have trained on the reference tool's positions. The set readers now keep
only `source == "human"` rows (DECISIONS 2026-12-05 (g), overnight addendum).

**Limitations.** hn4's checkpoint records only its epoch, so its store comes from the
documentation and the dates. Every `crops_reolink` version is clean of set crops, so the answer
holds whichever version it used. Stores that were deleted could not be checked.

**Correction (2026-12-06, round 12).** The scan above missed the research trees `G:\v4bench` and
`G:\ballresearch`. A rescan of 128 store indexes (G:, `D:\training_data`, `F:\training_data`,
`F:\archive`) finds 24,044 crops named after far-label sets in 8 stores, all built 2026-06-15 to
06-17: `G:\v4bench\{hm_smoke, hm_proof, hm_crops_c128, hm_crops_c128_fm430_combined,
…_tw7680_np8, …_tw7680_np1, …_tw7680_np1_hn1}` and `G:\ballresearch\hm_ds_v2` (counted for the
13 single-segment sets below; other sets were not counted). They were read before the
`source == "human"` filter existed, so they may hold reference-tool rows. Checkpoints trained on
them (the `hn1` store lineage) fail the rule on that ground; hn4 already fails it through
`crops_reolink` and is scored for information only, so no verdict here changes. Whether a current
arm descends from these stores by warm start was not checked.

**Wrong-frame decode (found and fixed in round 12).** From commit 572d6bd7 (2026-12-04) the
heatmap base build decoded a far-label set whose clip is one game segment as game-wide frames
whenever all raw segments existed: a `__seg12` label at frame 64 was cut from segment 0's frame
64. Verified on the server: the Cleveland `__seg12` strips differ from their own local frames by a
mean of 0.25-0.26 grey levels and from the game-wide reading by 10.7-13.1. 1,127 human ball
positives in 13 sets were exposed. No store was built from far-label sets after 2026-12-04, and
earlier code decoded the clip itself (June: `av.open` of the clip; July on: one local segment),
so no store or checkpoint holds a wrong-frame crop. `build_human_crops` decoded these sets
clip-locally in every version. The fix is one shared `segment_decode.FrameBasis`.

---

## EXP-PROV-1: B's training data against the clean-provenance rule, checked on the server data (2026-12-05)

**Rule (DECISIONS 2026-12-05):** no model is trained on another model's outputs; a fast model is
trained on human labels only (hints from a model are allowed only when a person confirms them).

**Method.** Read-only on the server. Copies were made to `G:\pipeline_work\test\prov_audit\` and
analysed inline; the gate, its queue, labels and checkpoints were not touched. What was copied:
- the 34 `*__cleanlink_play` / `*__cleanlink_nearmid` review sets (manifests + verdicts);
- `cleanlab/dets_link_k1b6s15m0.7g15_reviewed`;
- the stage-3 proposal files (`cleanlab/out/multi`, 18 games);
- the `tiles_link` COCO files;
- every game's `game.json` + `ball_labels.jsonl`;
- the 42 surviving review sets behind the human labels;
- the chain scripts and logs, and B_conv's `training_config.json`.

The checked identities match STATUS:
- directory sha256 (sorted name + bytes) 35bdfe3852c42314;
- train b7c9daebcdd4293c;
- valid f5344f5568b4c2c8.

**1. The 512 linked labels: each one is a person's verdict. 0 exceptions.**
- 561 queued frames over 17 games (386 play + 175 near/mid, matching LABELING_LOG).
- Every frame has exactly one verdict row with `source: human` and a timestamp (13:25-17:06 UTC
  12-04). No frame was reviewed in two sets, no verdict exists for an unqueued frame, and no queued
  frame lacks a verdict.
- 5 sets queued 0 frames (Kenmore both; their files are empty). The val game
  (Cleveland Force) has no sets and an empty file.
- In the far-label UI a verdict is written only on a key or a click (C = hint correct, a click =
  ball here, N / O / B = not visible / out of play / obscured). Next, previous and skip write
  nothing, and nothing is timed. Committed history of `far-label.html` has no bulk accept.
- `apply_verdicts` (the same code from dcc0f040 to HEAD) refuses a run in which any linked label
  was never reviewed.

| outcome | play | near/mid | total | in the 512 |
|---|---|---|---|---|
| accept (exact hint) | 2 | 0 | 2 | 2 |
| ball clicked, ≤5 px from hint | 219 | 94 | 313 | 313 |
| ball clicked, 5-30 px | 1 | 22 | 23 | 23 |
| ball moved, >30 px | 126 | 48 | 174 | 174 |
| reject (not visible 20, obscured 22, out of play 7) | 38 | 11 | 49 | 0 |

- Every one of the 512 rows is `src: human` and sits at its verdict's x/y (within 0.05 px).
- No row lies on a rejected frame, and every ball verdict produced a row.
- Orphans: 0. Clicks at ≤5 px are effectively confirms; the label is the click, not the hint.

**2. Hint lineage of the 512: public pretrained open detectors only. Nothing from the reference
tool, nothing from a model we trained.**
- All 18 stage-3 proposal runs (`chain1b.ps1`, `chain1.log` lines 82-116) are
  `propose --labeler rfdetr --verify-with owlv2 gdino`, with no `--weights`. So:
  - RF-DETR Base, COCO-pretrained, "sports ball" class. The library's own `rf-detr-base.pth`
    passed its MD5 check (log); sha256 D8F70210E425A4A4.
  - OWLv2 `google/owlv2-base-patch16-ensemble`, HF revision cfd3195b.
  - Grounding DINO `IDEA-Research/grounding-dino-tiny`, revision a2bb814d.
  - All three are Apache-2.0 for code and weights.
- All 561 manifest hints appear verbatim (±0.05 px) in those proposal files: verifier agreement
  k=3 for 370, k=2 for 110, k=1 for 81.
- The burst linker uses `rerank`, a hand-written tracker with no learned weights.

**3. B's tiles, annotation by annotation.** Each annotation's ball centre (tile origin + box
centre, from the file name) was matched against the label sources.

| split | images | annotations | human GT | linked (move / accept) | unmatched |
|---|---|---|---|---|---|
| train | 5,170 | 2,585 | 2,073 | 510 / 2 | 0 |
| valid (= test) | 832 | 416 | 416 | 0 | 0 |

- **Rejected hints:** none appears. No annotation lies on a rejected frame or on a human
  no-ball frame.
- **Moved hints:** each lies at the reviewed point, never at the hint. One frame (Upper 90
  41355) has its click 0.1-0.4 px from the hint, so both points pass the tolerance.
- **Non-human rows:** the `ball_labels.jsonl` files hold 549 across all 78 games (465 in B's
  17 games, all the reference tool's seeded rows that no one judged; the review sets' verdict
  files hold the same 465 under that source). None is a target: every human-GT annotation
  matches a `src: human` row within 0.2 px.
- **Gate games:**
  - `heat__2026.05.31_vs_Spencerport_gold_2_away`, `heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away`
    and `heat__2026.07.06_vs_Chili_Vortex_away` appear in no train, valid or test image (negatives
    included).
  - Train covers 16 games and valid 1 (Cleveland Force).
  - `heat__2026.05.27_vs_Chili_Vortex_away` is a different, May game.
- **Checkpoint:**
  - B_conv's `training_config.json`: `dataset_dir` cleanlab\tiles_link, `pretrain_weights`
    the library's public `rf-detr-small.pth` (sha256 D81979A9213A2109), `resume` null.
  - The tile files (12-04 13:44) predate B's training (12-05).
  - B_conv = B_final `checkpoint_best_ema.pth` (DD4B2C01F09D0CB9); B.onnx 0207B0C170C69EFB.

**Exception: the 2,489 human-GT targets were judged on hints from models (2,073 train + 416 val).**
Every one is a person's verdict. But the June-July review queues they came from were seeded from
the reference tool's detections and from `hm_reolink_hn2`, our earlier heatmap model. That model
was itself trained on the reference tool's outputs. Tracing each target to its set's verdict row,
by coordinates, within 0.6 px:

| hint shown on the frame | exact accept | ≤5 px | 5-30 px | >30 px | total |
|---|---|---|---|---|---|
| reference tool's detection (manifest's seeded flag) | 281 | 543 | 157 | 494 | 1,475 |
| set built with `hm_reolink_hn2` candidates (no seeded flag) | 0 | 55 | 6 | 359 | 420 |
| other / unrecorded (gap frames, frame-centre placeholder) | 7 | 1 | 32 | 500 | 540 |
| verdict found, frame ambiguous (repeated point) or not in manifest | | | | | 32 |
| set no longer on the server (`Cleveland __diverge` 12, `Fairport 05.30 __diverge` 7, `Irondequoit __disagree` 2, `Pittsford 18.28 __disagree` 1) | | | | | 22 |

- Of the 2,467 that have a review record, 2,435 matched a `source: human` verdict with a timestamp
  (2026-06-16 to 07-12); the other 32 are the ambiguous / not-in-manifest row above.
- 873 of those sets' verdicts predate 2026-07-02, when the deployed far-label UI was first
  committed (#99). The UI code those verdicts were made with cannot be read from git.
- **Reading under the rule's text:** every target is a person's decision, and a model's hint is
  allowed when a person confirms it. So by the letter, B complies.
- **But** the hint lineage of the human GT does reach the reference tool and a model we trained.
  The "public open detectors only" statement holds for the 512 linked labels, not for the 2,489
  human-GT targets. The 22 targets whose review sets are gone trace to a person only through their
  own `src: human` row, not through a verdict record.

**Evidence (copies in `G:\pipeline_work\test\prov_audit\`; zips `prov_audit.zip` sha256
1415df90690f9553e39a62d081206d79cff685f66c447602277664c2b90014f8 and `prov_audit_hset.zip`
ac164f269b8abbd3c7ab7a9bcc3dcea8405bebb471be19a3df05ea9436984692):**

| sha256 | file |
|---|---|
| b7c9daebcdd4293c8db0f21b6f4943e1b2fe3423521e2cfbe095dd5b88838d31 | tiles_link/train/_annotations.coco.json |
| f5344f5568b4c2c85fba89c7b755e68568369c471e2d1ee2a2767f63a3ee06f4 | tiles_link/valid (and test)/_annotations.coco.json |
| 35bdfe3852c423142fca9ed60ffa00b96a1d377a38d5eba8a46d8814830108ce | dets_link_k1b6s15m0.7g15_reviewed (dir: sorted name + bytes) |
| e8ce5da07daf6302e49ffd72943f6b17c41f5caa9048d73bd9c601ffa56c88f0 | the 34 cleanlink review sets (dir hash, 79 JSON files) |
| 23f6a55ba1cff0a6c8852dc4802760c2d7ca4af789a21276acb12e86fd2bc8b3 | out/multi proposal files (dir hash, 18) |
| 1dcfad8220dcca3e7ad5e166d082b396f5f153a577040d2f2a1266eff0c04520 | the 42 human-GT review sets (dir hash, 86 JSON files) |
| e9c211e81f6127d5d6399f18ca988fea727b7d4b5df86f27f7ef182732e56e88 | gate/B_conv/training_config.json |
| d443f8c3da99e93aa31aa03f2688740aa4fb0d2abe895005de34a6bf0dad9fe3 | cleanlab/chain1b.ps1 |
| 292eea5482801efc0ef6f451064ae26bbeade7268dee122a10c56802552024ee | cleanlab/chain2.ps1 |
| 036c8baffe46289029e8109e664d0ea06c125009e9365428446775053843541d | cleanlab/logs/chain1.log |
| D8F70210E425A4A4234D547737F57500BCC4AC24A333B99E33D9D5A371E0B80F | rf-detr-base.pth (proposer) |
| D81979A9213A2109345158CE9232668DF4C1AE52E9B8DB3F2EC0A8CBAD959B33 | rf-detr-small.pth (B's init) |
| DD4B2C01F09D0CB96E673B935769ECEC846A9EE04A2CA5F83754F74697CBA839 | gate/B_conv = B_final checkpoint_best_ema.pth |
| 0207B0C170C69EFB44C5A5179F52CF92DB1BB3F7CC86777B816C4F0DADF8CE30 | gate/models/B.onnx |

Dir hashes = sha256 over the sorted relative paths and bytes of every file.

**Conclusion.**
- The 512 linked labels pass cleanly: each is a person's verdict, on hints from public pretrained
  open detectors only. No rejected hint is kept, and no moved hint stays at its proposed point.
- The tiles contain only human-sourced targets: 0 unmatched, 0 of the 549 non-human rows, no gate
  game.
- The open question for the go/no-go is the 2,489 human-GT targets. They are person verdicts on
  hints from the reference tool and from a model we trained:
  - 281 are exact accepts of a reference-tool hint;
  - 22 have no surviving review record.
- Whether person-confirmed hints from those sources satisfy the rule is Mark's call. Nothing was
  changed.

---

## Chain 2: ball detectors trained on clean labels, five arms on Spencerport (2026-12-05)

**Arms** (all on the same clean-label tiles; none uses any earlier model's labels):

| arm | what |
|---|---|
| A0 | heatmap, human labels only |
| A | heatmap, clean labels |
| B | RF-DETR Small, clean labels, about 3 epochs |
| C | D-FINE Small, clean labels, 86 min (about 7 epochs; val recall peaked at epoch 5) |
| D | RF-DETR Base, zero-shot |
| E | the current model, the baseline |

**Correction (2026-12-05 ~11:00).** The SPC-18k, SPC-134 and FAIR-6k runs scored only the labelled
frames (`eval_detector --gt-frames-only`, about 20 frames apart on SPC-18k). `eval_detector` itself
warns that tracker rows are not meaningful in that mode: the tracker sees no frames between labels.
Their candidate ceiling and top-1 rows are valid. Their "tracker" rows are not, so they appear in
italics below and are not used. This write-up first led with those rows, and an earlier version read
the jump from them to the dense stride-8 window as a "stride-8 effect". That jump is the same
artifact: every arm rises once the tracker sees consecutive frames. The meaningful tracker
comparison is the dense stride-8 window below.

**Tracker on a dense window: SPC g 3397-9382, every 8th frame (749 frames, 134 human labels),
R5m / R10m / R15m:**

| arm | tracker | candidate ceiling | top-1 |
|---|---|---|---|
| A0 | .201 / .321 / .500 | .754 / .896 / .948 | .172 / .194 / .239 |
| A | .164 / .328 / .582 | .836 / .903 / .948 | .269 / .306 / .358 |
| E (current model) | .269 / .373 / .433 | .701 / .940 / .963 | .381 / .418 / .440 |
| D | .455 / .672 / .843 | .694 / .896 / .948 | .291 / .425 / .485 |
| **B** | **.597 / .701 / .784** | .851 / .955 / .963 | .448 / .507 / .619 |
| C | .493 / .701 / .858 | .836 / .940 / .955 | .388 / .425 / .530 |

On 134 labels one label is 0.7 points. B and C lead the tracker. B leads at 5 m, and C and D lead at
15 m. All three box models are far ahead of the heatmap models, the current model included
(R10m .70 against .37).

**Detector tier, SPC-18k (g 5473-23473, 905 human labels, labelled frames only), R5m / R10m / R15m:**

| arm | *tracker (not meaningful)* | candidate ceiling | top-1 |
|---|---|---|---|
| A0 | *.157 / .266 / .351* | | |
| A | *.254 / .330 / .420* | | |
| E | *.293 / .385 / .476* | | |
| D | *.232 / .330 / .414* | | |
| B | *.536 / .655 / .723* | .807 / .913 / .952 | .442 / .492 / .538 |
| C | *.388 / .499 / .582* | .683 / .856 / .917 | .172 / .235 / .281 |

The referee's per-stratum tracker rows on SPC-18k come from the same labelled-frames runs, so they are
not used either.

**Referee (`compose_verdict`) hierarchy walk.** It prints a **DISQUALIFIER** for B against A:
"decisive primary-family regression (SPC-18k ceil d=-0.018)", with events 8 against 17 and
pm = 0.027. B's top-1 is decisively better on every instrument: SPC-18k +.179, SPC-134 +.231,
FAIR-6k +.646. C gets the same flag (ceiling -.053), and A against E is disqualified for FAIR-6k
top-1 -.583. B beats D decisively on SPC-18k (ceiling +.145, top-1 +.233).

**Why B goes to the release gate anyway (Orchestrator, 2026-12-05).** The referee's rules were
written for promoting one detector over another on detector rows. The release gate (DECISIONS
2026-12-04: rendered in-frame share of active play, 90% on the pooled point estimate, as
confirmed in DECISIONS 2026-12-05; this line first said the Wilson lower bound) now decides
what ships. A 1.8-point ceiling dip within noise (8 against 17 events) does not outweigh an
18-65 point top-1 gain. The verdict is recorded here and not overridden silently.

**Aim, the whole Spencerport game** (5,985 frames, 133 human ball labels; agreement and distance
are against the camera aim of a reference broadcast of the same game):

| arm | agree within 600 px | median abs dx (px) | labelled ball in view |
|---|---|---|---|
| B | .598 | 455 | .970 |
| C | .609 | 490 | .962 |
| D | .547 | 536 | .977 |
| E (current model) | .495 | 623 | **.571** |
| A | .387 | 793 | .962 |
| A0 | .327 | 922 | .752 |

The current model keeps the labelled ball in view only 57% of the time. Every model trained on clean
labels except A0 keeps it in view 96-98%.

**Cost on the GTX 1060** (PyTorch, ms per frame, CUDA / CPU): heatmap 1,138-1,157 / about
15,000; B 1,755 / 13,969; C 1,692 / 16,947; D 2,909 / 22,039. B costs about 1.5x the heatmap
on CUDA.

**FAIR-6k in play only.** FAIR-6k (g 47640-53640) is mostly half-time: 126 of its 175 labelled balls
fall between the halves (Fairport 06.06 halves g 0-48388 and 54571-96419, human-set). Re-scored on
the 49 in-play labels (ceiling and top-1, R5m / R10m / R15m; with n = 49, one label is 2 points):

| arm | ceiling, all 175 | top-1, all 175 | ceiling, in play | top-1, in play |
|---|---|---|---|---|
| A0 | .903 / .914 / .914 | .171 / .200 / .206 | .918 / .959 / .959 | .429 / .469 / .490 |
| A | .977 / .994 / .994 | .143 / .154 / .154 | .939 / .980 / .980 | .408 / .449 / .449 |
| B | .960 / .966 / .971 | .800 / .800 / .800 | .857 / .878 / .898 | .551 / .551 / .551 |
| C | .954 / .960 / .960 | .691 / .697 / .714 | .857 / .878 / .878 | .531 / .551 / .612 |
| D | .954 / .960 / .977 | .834 / .834 / .869 | .837 / .857 / .918 | .469 / .469 / .592 |
| E | .994 / .994 / 1.000 | .714 / .714 / .737 | .980 / .980 / 1.000 | .449 / .449 / .531 |

Half-time is what made FAIR-6k's top-1 look decisive (A against E -.583, B against A +.646). In play,
the arms sit within about 0.16 of each other on 49 labels, and E has the highest ceiling. FAIR-6k
counts as a half-time stress test, not a measure of play. The referee's FAIR-6k rows above use all
175 labels.

**What the detection mask hides (EXP-MASK-1).** The production mask hides 41 of SPC-18k's 905
labelled balls. That caps any arm's SPC-18k candidate ceiling at 0.955, and B's 0.952 at R15 is at
the cap. Only one of those events is in play: a corner kick with the ball on the line, about 0.4% of
the labels. The rest are balls behind the goal lines or at the top edge of the frame, so the cap
barely matters for in-play coverage. SPC-134 loses 1 of 134 and FAIR-6k none.

**Human-only selector (EXP-BALL-73).** Trained on arm A's candidates. Its result is in EXP-BALL-73.

**Decision.** B goes to the release gate first, after training to convergence (EXP-BALL-74).
**Fallback order if B fails (pre-declared 2026-12-05):** B, then the better of C and D by dense-window
tracker R10m (C, .701 against .672), then the current model, then A. The second dense-window
follow-up first planned for the "stride-8 jump" is dropped, because that jump was the
labelled-frames artifact.

---

## EXP-BALL-73: a selector trained only on human labels, on arm A's candidates (pre-declared, 2026-12-04)

**Why:** in chain 2, arm A (heatmap detector on clean labels) puts the ball among its candidates more
often than arm E (SPC-18k candidate ceiling R5m .800 vs .693, median 0.6 m vs 1.7 m) but ranks it worse
(top-1 R5m .255 vs .312; FAIR-6k .143 vs .714). The product picks with the selector, and the current
selector (v7, EXP-BALL-44) was trained on labels snapped from the reference model's track
(`build_selector_labels` without `--human-only`). So v7 is not a clean-label component, and it was fitted
to another detector's candidates. This arm retrains it on arm A's candidates from human labels alone.

**Data:** the 12 non-held-out games with human labels in `ball_labels.jsonl` (2,529 human ball labels,
plus their human not-visible frames). Held out, never trained on: Spencerport 05.31, Irondequoit 06.15,
the chain-2 eval games (West Seneca 05.31 14.40, Fairport 06.06, Lakefront Sullivan 06.06) and the
release-gate games (07.06, 07.12).

**Method:** for each game, `eval_detector --gt-frames-only --also-novis --dump-cands` with arm A's
checkpoint over the whole labelled span (A's candidates on every human-labelled frame), then
`build_selector_labels --human-only` (gold balls snap to a candidate within 2 m, not-visible frames
become "none", nothing else is supervised), then `kill_test_selector` (same recipe as v7), then
`export_ball_selector`. GPU for the dumps (~1.5 h, after chain 2); the selector trains on CPU in minutes.
`eval_detector` now reads only `src=human` rows as ground truth; `ball_labels.jsonl` also holds
model-sourced rows (82 on Spencerport), which earlier runs counted.

**Pre-declared comparison (A + v7 vs A + this selector):**
1. Primary: the release-gate in-frame % (DECISIONS 2026-12-04) on the three gate games.
2. Secondary: detector→tracker R10m on the SPC stride-8 window (arm A's dump).
Adopt this selector for the clean chain if (1) is at least A + v7's and (2) is no more than 0.02 worse.
If it loses, the clean chain still cannot ship v7 as "clean"; the next step is more human selection labels.

**Result (2026-12-05 02:02): selector trained; the pre-declared comparison is still pending.**
Arm A's candidates were dumped on all 12 games, giving 2,452 training frames (527 of them
not-visible). The selector trained to a best validation loss of 2.199 at 60 epochs (T = 1.00) and
was exported as `gate\selA\selector_humanonly_A.{pt,npz}` on the GPU server.
Diagnostic only, not a pre-declared measure: on arm A's held-out SPC-18k dump the learned argmax
reaches R15 .403 against the raw-score argmax's .358 (far .435 against .339; near .211 against
.474). The pre-declared measures come from arm A's gate chains with this selector (queue item 030,
skipped if a model passes) and the SPC stride-8 tracker R10m.

---

## EXP-FIELD-1: field detection on the release-gate games — one of two finds no field (2026-12-04)

**Why:** the release gate (DECISIONS 2026-12-04) scores the ball model through the product chain on
held-out recent games. Two of its three games (2026.07.12 vs Niagara Falls, 2026.07.06 vs Chili Vortex)
had never been processed, so their field polygon came from the product's own `field_detect` step, the
one a camera manager's install runs.

**Method:** `video_grouper.pipeline.steps.field_detect._detect_field_polygon` with the default
`FieldDetectStepConfig` (12 frames across the middle 80%, keypoint floor 0.5, at least 6 confident
keypoints) on each game's `combined.mp4`, CPU, with the published `field_outline_v2.onnx`. The
polygon was drawn on a mid-game frame and checked by eye.

**Result:**

| game | confident keypoints | mean score | polygon |
|---|---|---|---|
| heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away | 6/10 | 0.557 | 10 points; follows both touchlines and the end corners |
| heat__2026.07.06_vs_Chili_Vortex_away | 3/10 | — | none (below the 6-keypoint floor) |

Chili Vortex is an ordinary daylight game at Parma Town Hall Park with clear white lines; nothing
about the footage explains the miss.

**Conclusion:** on a game like this the shipped chain gets no polygon, and ball detection, which
needs a complete ten-point outline, does not run. The gate uses a hand-drawn polygon for this game.
Follow-up after the gate: find why the field model misses this venue and fix it (more training
venues, or a softer floor with a check), then re-run this table.

---

## EXP-BALL-82: the next ball model, detection and following, trained and tuned on the RTX 4070 (program plan, pre-declared 2026-12-06 ~22:00, revised r2 ~23:45 after the review's NO-GO, before any run; needs the independent go/no-go review first)

**Mark's request (2026-12-06):** "I want to figure out how to train a new ball detection and ball
following model - you need to prioritize that until we have a complete plan, and can start
training on the 4070".

**The goal, in Mark's words (binding; every decision below is judged against these):**
- "in the end, I really don't care exactly where the ball is, as long as it is within the frame
  that we render." (DECISIONS 2026-12-05 (d))
- "The goal is to be able to have broadcast style footage that smoothly follows the ball
  continuously". So there are no jumps, whip-pans or jitter.
- "It's important to have continuity over time - each new frame is preceded by the ball
  location(and framing) of the previous frame".
- "the ball can't teleport, it follows physics, it is probably close to the cluster of players".
  And: "there's probably a max speed. The geometry of the field determines how quickly the ball
  can move across a 2D space. Gravity determines how the ball falls out of the air."
- "The other constraints (physics, field outline, rules of soccer affecting what happens when the
  ball goes out of bounds) and documented experiments are to provide the best chance of reaching
  the goal and not being distracted by things that are actively detracting from it".
  - These priors reject spare, warm-up and off-field balls.
  - They are never a hard in-field filter. The game ball is outside the outline at every
    throw-in, corner and goal kick (EXP-GATE-SPC-CHECK).
- The ship requirement (DECISIONS 2026-12-04): a 90-minute game processed overnight on a laptop
  without a dedicated GPU, or on a recent phone or tablet.

**This entry adds no new design. It joins existing records into one run order for the 4070, and
fixes the routing between them.**
1. **Following:** the ball-in-frame design, `training/docs/BALL_IN_FRAME_DESIGN.md` draft 6 (PR
   #282, branch `design/ball-in-frame-system`, 4f62b990). It is adopted by reference and
   unchanged:
   - its development benchmark, working and confirmation sets;
   - E0 to E9 and N1 to N5;
   - the S1 to S9 limits and how they bind (section 4.9);
   - its outcome rules (section 6).

   Where this entry summarises draft 6, draft 6 wins.
2. **Fast detection:** EXP-BALL-81 (YOLOX-Tiny on human labels). Its step 3 is this program's
   first training job (J1); see "J1".
3. **Selector context:** EXP-BALL-80 (amendments 1 to 4). Its estimator decides only its own
   adoption. J1, J2, J3, S1, the E-rows and E9 do not depend on it, and are not held by it.

**What the evidence says, and why following comes first (records, not memory):**
- **Detection is mostly there.** On the dense Spencerport window, B's candidate ceiling is R15
  .963. B's top-1 is .619, and B through the tracker .784 (Chain 2, 2026-12-05).
- **Selection dominates the misses.**
  - On the first gate score (B raw + v7, known invalid, information only): 87 selection misses,
    28 detection and 0 planning (EXP-GATE-SPC-CHECK).
  - On the fit games with the current model + v7: 71, 30 and 1 (EXP-BALL-80 review).
  - The track parks on a near-static object a median 87 m from the ball, or follows a moving
    wrong object about 50 m away (design section 3).
- **A tracker over weak evidence locks onto distractors.** In EXP-BALL-09 (2026-06-24, clean
  continuous Spencerport GT), `track_ball` recovered the right candidate in 20 of 90 recoverable
  frames.
- **Smoothness is not met today.**
  - On the fit games, the planner's commands reach 43 to 71 °/s of pan and 171 to 247 °/s² of
    acceleration (design 4.9).
  - On Spencerport, a median 16 to 17% of the rendered frame is black (EXP-GATE-SPC-CHECK),
    against draft 6's 5% limit.
- **Speed is not met today.** B takes 27 to 29 h per game on the Iris Xe at stride 4
  (EXP-DEV-4).

### Splits (fixed before any run)

| Role | Games | Used for |
|---|---|---|
| Detector training | EXP-BALL-81's 16 games, under the current exclusion list. Their tiles are built by EXP-BALL-81 step 2 at its GO commit | YOLOX, and any detector retrain |
| Detector validation | `flash__2026.05.09_vs_Cleveland_Force_SC_White_home` | checkpoint choice only |
| Development, deciding | `heat__2026.05.30_vs_Fairport_away`, `heat__2026.06.08_vs_Hilton_Heat_Flaitz_away`, `heat__2026.06.06_vs_Lakefront_SC_Sullivan_away`, `heat__2026.05.28_vs_Fairport_away` | every following and recipe decision (design section 6) |
| Development, reported only | `heat__2026.06.07_vs_BU15_-_Flaitz_away` | printed in this program; decides nothing here |
| Gate | Spencerport gold 2 05.31, Niagara Falls 07.12, Chili Vortex 07.06 | read once, for the frozen finalist (unchanged gate, 0.90 pooled) |
| Never used for following decisions; detector training games | `heat__2026.06.04_vs_Irondequoit_away`, `heat__2026.05.27_vs_Chili_Vortex_away` | in EXP-BALL-81's training list, as its step-2 command pins them. They are not a development, scoring or recipe game here (draft 6's same-opponent guard) |
| Never used | Irondequoit 06.15, West Seneca 05.31, Fairport 06.06 | — |

- **Detector in-sample limit (design section 8).** Lakefront SC Sullivan 06.06 is the only
  deciding game held out of detector training. On the other three, the candidates are in-sample.
  - **Following decisions (E0b to E8, N1)** compare arms on the same detections. They decide on
    the pooled comparison over the four deciding games.
  - **Detector-changing decisions (E9 (b) and (c), DQ)** also decide on the pooled comparison, by
    draft 6's rule. Sullivan's row is reported beside it. Any claim that the change holds on an
    unseen venue rests on Sullivan alone and is stated as one game.
- **BU15.** EXP-BALL-80 uses BU15 as one of its two fit games under its own rules, and that is
  unchanged. In this program BU15 is reported only. An EXP-BALL-80 adoption enters here only as a
  named arm on the deciding games' working set, where BU15 decides nothing.
- **Selector per deciding game (no in-sample selector score).** B_selB's recipe is the one the
  gate uses (EXP-BALL-79 amendment 2), at seed 0. Its training games are
  `selector_guard.TRAINING_ALLOWLIST`.

  | Deciding game | Selector | Why it is out of sample |
  |---|---|---|
  | Fairport 05.30 | EXP-BALL-79's fold for this game from `b_arm`'s choose run, in the gate's window setting (`selB_fold_heat__2026.05.30_vs_Fairport_away.npz` or `selB_window_ko_fold_heat__2026.05.30_vs_Fairport_away.npz`) | trained without this game |
  | Fairport 05.28 | a new leave-one-game-out fold: the same recipe on the allowlist minus Fairport 05.28 (CPU, `selB_run`) | the game is in the allowlist, so the gate selector would be in sample there |
  | Hilton 06.08 | the gate selector, `selB/selector_humanonly_B.npz` | not in the allowlist (checked in `training/cli/selector_guard.py`) |
  | Lakefront SC Sullivan 06.06 | the gate selector | not in the allowlist |
  | BU15 06.07 (reported only) | EXP-BALL-79's BU15 fold | trained without this game |

  Before any scoring run, each selector's sha256 and its training games are written here. The
  scorer refuses a run whose selector does not match.

### Metrics (pre-declared; draft 6's rules govern)

- **Decides: in-frame share.** The share of active-play frames with the labelled ball inside the
  rendered view, on the working set of the deciding games. It is read by draft 6 section 6's
  order: superiority, or non-inferiority with its declared margin and benefit. **The per-game
  guard applies to superiority only.**
- **Must hold: S1 to S9, exactly as draft 6 section 4.9 binds them.** They come from the
  per-frame view the renderer executes, over every active-play frame of each deciding game, game
  by game. They are label-free.
  - **Comparator hold.** An arm that keeps the comparator's planner is held to its comparator,
    measure by measure: no p95, p99, count or maximum above the comparator's; S7 within its
    allowances; black no worse.
  - **Full table, absolute limits included.** It binds E2, N1, every arm on an adopted offline
    planner, and the finalist. The limits are 45 °/s pan, 40/120 °/s² acceleration, hunting
    halved, 8 %/s zoom, black at most 5% of the frame on every frame, and 15 °/s tilt.
  - The baselines are frozen on the B_selB chain before any challenger runs. A missing baseline
    or a violated binding limit stops the run with a non-zero exit.
- **Diagnostics only:** R5/R10/R15, top-1, candidate ceiling, and the miss classes by band.
- **Cost:** hours per 90-minute game on the Iris Xe (host laptop for any product claim), the
  GTX 1060 (CUDA and DirectML) and the 4070. A recipe meets the ship requirement only at 8 h or
  less on a target device.
- **Load profile (every 4070 job), written into its result record:**
  - GPU utilisation, memory used and board power, sampled every 10 s by nvidia-smi;
  - peak process RSS, mean CPU %, and the lowest available RAM;
  - wall time per stage, s per frame or s per epoch;
  - the power mode at start and end.

  Each E9 product run on the host laptop reports CPU %, iGPU busy, RSS and hours.

### How "following" is trained, tuned and evaluated

- **There is no end-to-end learned follower in the first line.** Labels are about 20 s apart. A
  sequence model trained on clean history would meet its own mistakes in use (exposure bias;
  design 4.10).
- **Learned:** the human-only selector. It is trained on CPU (the 4070's), with the folds above.
- **Fitted:** ground and air speed priors, restart regions and timings, and the track and path
  weights. They are fitted on human labels of non-gate games and recorded before use (design
  section 8). The 36 m/s cap and gravity come from physics.
- **Solved:** the camera path, one optimisation per half under the S limits. It widens before it
  jumps (design 4.8, E2).
- **Evaluated:** each row on the working set, in draft 6 section 7's order. The frozen finalist
  is read once on the confirmation set, then once on the gate.

### Run order (4070 = JARED-LAPTOP, NVIDIA GeForce RTX 4070 Laptop GPU, Performance power mode; FLEET section 8)

Every GPU job sorts after every gate job in the laptop queue. **J1 is gated only by EXP-BALL-81's
GO** (it does not wait on this entry's review). **J2 onward wait on this entry's GO.** Times are
estimates, replaced by each run's log.

| # | Job | Where | Estimate | Starts when |
|---|---|---|---|---|
| J1 | **First training job:** EXP-BALL-81's tolerance check and step 3 exactly as written at EXP-BALL-81's GO commit (round 5a or later) | 4070 | tolerance check about 0.5 h; training 0.75-2 h; EXP-BALL-81's cap holds | EXP-BALL-81's GO, its steps 0-2 done on the server, tiles copied and checked |
| J2 | The clean B_selB chain on the four deciding games: pinned B.onnx (`0207b0c1…`) detects each half once, then CPU replay selects and plans with the approved per-game selector | 4070; Fairport 05.30 on an RTX 3060 Ti; replay on CPU (amendment 2) | about 98.8k detected frames, about 41 h on the 4070 alone (amendment 2), plus staging and CPU replay | this entry's GO; detection after J1, or first if EXP-BALL-81's GO comes after the gate's laptop jobs end (Orchestrator); each replay waits for its pinned selector |
| S1 | **The decisive first experiment** (below): design E0 and E0b on J2's chains | 4070 CPU | under 1 h | J2 done, selectors written |
| — | Mark labels the working set: 400 frames, about 29 min (300 frames and 21 min if EXP-BALL-80 has labelled its Fairport 05.30 frames) | — | — | the shared reserved-frame-id check exists (design section 6), and the first comparison is ready |
| E-rows | Design rows E0b to E8, N1, and pilots N2 to N5, in design order | 4070 CPU; E7's person pass on the 4070 GPU | minutes to hours each | design section 7.2 |
| J3 | YOLOX candidates on the deciding games, for E9's screen only | 4070 | decode-bound, about 1-2 h per game; refused past 4 h per game | E9's prerequisite (every row above final) |
| E9 | The detection-cost recipe, chosen on the deciding games (see "E9") | CPU screen, then 4070 product runs (J4) | J4: at most three recipes x four games, each at or below full-frame cost, 4-15 h per recipe | design section 7.2 |

**Gated, not queued (one line each):**
- **DQ, a detector-quality retrain** (B's recipe or YOLOX-S on the 4070, about 2-3 h each). It
  opens only on S1's rule, with its own entry and review.
- **A learned view model** (Mark's "return the frame", trained rather than searched). It opens
  only if N1 is adopted.
- **New-venue labels** (the far-ball labeller; Mark's viewport-tool idea). They are asked for only
  if DQ opens: the minimum that changes DQ's decision, with minutes stated first.

### S1, the decisive first experiment: where does the clean chain lose the ball, off the gate?

- **What it is.** Design E0 (readings 1 to 4, routing) and E0b, on the frozen B_selB chains from
  J2 with the selectors above. It is CPU only, on hard-frame human labels that already exist on
  the deciding games, so it costs Mark nothing.
- **Early read, information only:** EXP-BALL-80 step 0 on Fairport 05.30, from 008c's dump.
- **Routing 1, the design's own, unchanged.** E2 goes first if the planner's view misses its own
  target on 10% or more of frames. Otherwise the default order holds.
- **Routing 2, this entry's rule for GPU training (fixed now).**
  - **M** = every scored hard-frame click on the four deciding games that the frozen chain misses
    (the labelled ball is outside the rendered view), pooled.
  - **Q** = the clicks in M with a detection gap, as E0 reading 2 defines it: no candidate within
    the 36 m/s reach of the click, taken through the camera model at its most generous, on any
    sampled frame in the centred window from 0.5 s before the click to 0.5 s after.
  - **DQ opens if M ≥ 30 and 3·Q ≥ M.**
  - **DQ stays closed if M ≥ 30 and 3·Q < M.** GPU training stays on speed (J1, J3, E9).
  - **If M < 30, the rule is not decided at S1.** It is read once more, by the same definition,
    on the chain as it stands when E5 is decided: B_selB plus every row adopted by then. If M is
    still below 30 there, the outcome is final: "not decided, DQ closed".
  - This rule says where detection had a gap at the missed clicks. It does not say what caused
    any miss, and it credits no frame. Only an arm's own result does.
- **DQ and the working set.** If DQ opens at S1, before the working set is labelled, its arm (data,
  recipe, comparator) is declared before those labels exist. If it opens at the re-read after
  E5, once working results exist, it is compared on fresh frames: a new draw on the deciding
  games, outside both lists, asked of Mark then, with count and minutes.

### E9: how the detection-cost recipe is chosen (Orchestrator ruling, both B branches)

- **The tile recipe is chosen on the deciding games, on both branches of the B verdict.** No
  recipe, setting or veto is chosen on a gate game. The gate is read once, for the frozen
  finalist, its shipping configuration included. This supersedes the gate-game choice in
  EXP-BALL-81 steps 4 to 6 (Spencerport shortlist and adopt; Niagara Falls and Chili Vortex
  confirm) and in EXP-BALL-75's adopt rule, on the pass branch as on the fail branch (DECISIONS
  2026-12-06, "Tile recipes are chosen on development games").
- **At most three recipes:**
  - (a) B with tracked tiles and backfill (EXP-BALL-75's policy family);
  - (b) YOLOX proposals choosing B's tiles (EXP-BALL-81's arm);
  - (c) near/mid band routing, with YOLOX on near and mid tiles and B on far tiles.
- **The CPU replay screens only.** Replays of merged top-20 dumps can credit a ball from a tile a
  recipe skipped, or drop one a lone tile would have kept. So a replay ranks the recipes and
  their settings and decides nothing.
- **Product runs decide (J4).** Each recipe that goes forward runs through `ball_detect` with the
  recipe implemented in the product step, on the actual tiles and its declared inference grid.
  - It is scored on the shared scoring grid and the working set, by draft 6's non-inferiority
    rule with its declared benefit (detection time a quarter lower on every deciding game), timed
    by draft 6's timing protocol.
  - A recipe with no product implementation cannot be adopted. It is reported as screened only.

### J2 and J3 inputs and outputs, bound end to end

- **J2 clips are fresh and source-verified.**
  - Each deciding game's half clips are cut on the server by the gate's clip step
    (`render_gate half-clips`) into a new, empty directory. The job refuses a directory that
    holds any file, so no existing MP4 is reused.
  - Before cutting, the sha256 of every source segment and of `game.json` is recorded from the
    bytes read. The clip's frame count must equal the segments' (the step already refuses
    otherwise).
  - The clip, its sidecar, `game.json` and that record are listed in a `SHA256SUMS`.
- **J2 on the laptop.**
  - It checks every file against `SHA256SUMS` before use, and B.onnx against its pin.
  - It requires free space on C: of at least twice the clip's size plus 5 GB before copying; a
    shortfall exits non-zero.
  - It runs one half at a time, and in `finally` deletes the half's clip, work dir and local
    outputs, as `chili4070.ps1` does.
  - Every failed precondition, and any chain step not `ok=True`, exits non-zero.
- **Each J2 output is bound.** `produced_on.json` holds the game id, the `game.json` sha256, the
  clip's sha256 with its segment list and segment sha256s, the grid (clip frames with index % 4 ==
  0 and the clip's global offset), the B.onnx sha256, the GPU, driver and power mode.
  - The CPU replay and the scorer re-check all of these against the deciding game's manifest
    when they read a chain, and refuse any mismatch.
- **J3 dump contract.** `clean_label_proposals propose --labeler yolox --weights <J1 best.pth>
  --expect-weights-sha <J1 best_sha256> --game-dir <staged dir> --frames active --stride 4
  --ko-guard-s 0 --grid-anchor segment --burst 1 --tile 560 --overlap 64 --scale 1 --floor 0.05
  --top-k 20 --no-hwaccel --no-tf32 --device cuda`, at the same commit as J1.
  - The staged game dir is checked file by file against a server sha256 list.
  - The consumer accepts a dump only if all of the following hold:
    - its producer record says complete;
    - it names J1's checkpoint sha256, the game, the `game.json` sha256 and the video identity;
    - it is not `legacy_resumed`;
    - its frame set equals J2's sampled frames inside active play exactly.
  - The same space check, clean-up and non-zero exits apply as in J2. J3 is refused past 4 h per
    game.

### The B verdict, both branches

- **B_selB passes (≥ 0.90 pooled in frame on the three gate games):**
  - DECISIONS 2026-12-05 (e) still requires the shipping configuration to score 0.90. Under the
    ruling above, that configuration is E9's recipe, chosen on the deciding games. It is scored
    once on the gate, with the finalist.
  - J2 and the design program continue for the next model, on B_selB.
  - Recommended to Mark: release only after the S8 black share is fixed and he has seen the
    render side by side.
- **B_selB fails:**
  - The pre-declared fallback (C, then the current model, then A) is the gate steward's, and is
    untouched.
  - The development base stays B_selB (design section 6: "No gate result picks or changes the
    base").
  - J1 runs either way, because its checkpoint feeds E9.
- **Either way,** no gate truth enters any parameter, route, recipe or rule here.

### J1: EXP-BALL-81 step 3 at its GO commit

- **J1 is EXP-BALL-81's tolerance check and step 3 exactly as written at the commit that receives
  EXP-BALL-81's GO** (round 5a or later): its command, flags, weights path, tolerance rule and
  laptop paths. EXP-BALL-81 at that commit is the only specification. This entry does not
  restate its training text; where anything here differs, EXP-BALL-81 wins.
- **Gated only by EXP-BALL-81's GO.** The GO commit is written here, as a dated line, when it is
  given.
- **Venv (Orchestrator).** It is built fresh as `C:\sc-worker\venvs\<GO sha8>` by EXP-BALL-81's
  procedure: two layers, `--require-hashes`, the committed lock. `venvs\2bed023e` is not used.
- **Queue file:** `{"desc": "EXP-BALL-82 J1 = EXP-BALL-81 tolerance check + step 3 at its GO commit
  <GO sha8>", "cmd": "powershell -NoProfile -ExecutionPolicy Bypass -File
  C:\\sc-worker\\runner\\exp82_j1.<script sha8>.ps1"}`. Its name sorts after every gate item; the
  queueing worker sets it.
- **`exp82_j1.ps1`.** Every failed check exits 1. It never resumes.
  1. **Refuses unless all of these hold:**
     - the checkout's `REVISION` equals the GO commit recorded here;
     - the venv path is `venvs\<that sha8>`;
     - its `uv pip freeze` sha256 is recorded;
     - no `laptop-stack.lock` or `laptop-run.lock` is held;
     - the GPU is `NVIDIA GeForce RTX 4070 Laptop GPU`;
     - the power mode reads Performance at the start.
  2. **Checks every input** EXP-BALL-81's data-movement text names, at the GO commit.
  3. **Runs** the GO commit's tolerance check, then its step 3, verbatim.
  4. **Records the load profile** (above).
  5. **Ends with checks:** the power mode still reads Performance, the run is complete and not
     partial, and the checkpoint hashes to its record.
  6. **Pushes** the results to `\\192.168.86.152\training\deploy\results\exp82_j1\`. Each file is
     copied as `.tmp`, its sha256 checked, then renamed.

### Mark's standing suggestions (all of them, with status)

| Suggestion | Status |
|---|---|
| near/mid vs far: separate models or band routing | **Tested in E9** as recipe (c) (YOLOX near/mid, B far), timed on the deciding games. EXP-BALL-75's held-out bound (0.095 s per frame saved on the tracked path) is history, not a reason to drop it (design 9) |
| tracked tiles | **Tested in E9** as recipe (a), after the E-rows: it needs a trusted track |
| backfill a few frames after a miss | **Tested in E5**, and inside recipe (a) |
| the in-frame objective | **Used.** The decision metric, with S1 to S9 as guards |
| previous location as an input | **Used** as the motion model's prediction (design 4.4 and 4.5). **Tested** as selector features in EXP-BALL-80 (a1/a2, gated by its step 0) |
| player clusters | **Tested in E7** (track evidence and the fallback target, at most 0.25 h per game) and in EXP-BALL-80 (c) |
| more labels via the viewport tool | **Used narrowly:** the working and confirmation sets. New-venue labels only if DQ opens |
| matching the reference tool's speed | **A constraint.** E9 picks the cheapest recipe that holds in frame. The reference tool takes 1.75 h per game on the 1060 (STATUS 2026-12-05) |
| physical continuity | **Used:** a 36 m/s cap, ballistic flight and ground friction (design 4.4). **Tested in E4a/E4** |
| in-field and near-player-cluster selection | **Used as evidence, rejected as a hard filter.** 80 of 176 clicks are outside the outline (EXP-GATE-SPC-CHECK). Tested in E1/E3 (origin, alibi, restarts) and E7 (players) |
| "return the frame it thinks contains the ball" | **Tested as N1** (direct view search). The trained version is gated on N1 |
| hold where the ball was when play stopped; kickoff anchor | **Used** in E3 |

### Changes in r2 (2026-12-06 ~23:45, before any run): the review's NO-GO on 7d078cf8, and the Orchestrator's rulings

1. **Gate games choose nothing, on either branch.** The tile recipe comes from E9 on the deciding
   games; the gate is read once, for the finalist. This supersedes EXP-BALL-81 steps 4 to 6 and
   EXP-BALL-75's adopt rule on the pass branch too. Recorded in DECISIONS. (Blocker 1, ruling 1)
2. **J1 is EXP-BALL-81 step 3 at its GO commit, gated only by that GO.** The paraphrase of
   round 4's tolerance check and weights path is removed. The venv is built fresh under the GO
   sha8. (Blocker 2, ruling 2; amendment 1 folded in)
3. **Irondequoit 06.04 and Chili Vortex 05.27** are now "never used for following decisions;
   detector training games". (Blocker 3, ruling 3)
4. **S1's rule** is now 3·Q ≥ M, with E0's centred ±0.5 s window. The M < 30 case is re-read
   after E5, with a final outcome. The causal wording is removed. DQ's frames are declared.
   (Blocker 4, ruling 4)
5. **J2 and J3 are bound end to end:**
   - clips are fresh, in an empty directory, with their sources' sha256s recorded;
   - every output records game, source, grid and model sha, and is re-checked on read;
   - J3's flags are written out;
   - a space check, clean-up and non-zero exits are added.

   (Blocker 5, ruling 5; nit 1)
6. **E9 decides on product runs (J4).** The replay screens only. (Blocker 6, ruling 6)
7. **EXP-BALL-80's top-up** now weights each stratum's hit difference and scored share separately
   (EXP-BALL-80 amendment 4). (Blocker 7, ruling 7)
10. **r3 (2026-12-07 ~00:30, before any run): EXP-BALL-80 amendment 4 is stratified by game ×
    divergence**, with each cell weighted by its active-frame count, and the review's 2:1 example
    is added as a check: it gives +2.0, not +3.7. (r2 NO-GO, new blocker)
11. **EXP-BALL-80's estimator holds up nothing here.** J1, J2, J3, S1, the E-rows and E9 use
    draft 6's scoring and S1's rule. None of them reads EXP-BALL-80's step-2 or top-up estimate.
    That estimate decides only EXP-BALL-80's own adoption, so no job in this entry waits for it.
8. **Draft 6's comparator hold and the superiority-only guard** are restated. Each deciding game's
   selector fold is named. The pooled-versus-Sullivan reading and BU15's two roles are stated.
   (Should-fixes)
9. **The named fan utility** is replaced by "Performance power mode". (Nit 2)

**Independent review (2026-12-07 ~00:45): GO at 41715187** (round 3; rounds 1 and 2 were NO-GO,
every finding closed). The output is `_handoff/reviews/codex-exp82/out3.utf8.txt`. The one nit,
that check 2's "would wrongly have adopted" overstated it, was fixed afterwards in wording only.
J1 still waits for EXP-BALL-81's own GO; J2 onward may be queued.

**Amendment 2 (2026-12-07 ~09:00, before any J2 output exists; needs the independent review's GO
before any J2 job is released): J2 runs on two GPUs, each deciding game whole on one.**
- **Why.** J2 is larger and slower than declared above.
  - Its half clips hold 395,140 frames (about 98,800 detected at stride 4), read with
    `render_gate`'s own half-clip ranges on 2026-12-07: Fairport 05.30 41,340 + 35,520; Hilton
    59,720 + 53,900; Lakefront SC Sullivan 47,240 + 49,800; Fairport 05.28 53,640 + 53,980.
  - The 4070 ran this chain at 0.37 s per clip frame (1.47 s per detected frame): the Chili h2
    half of gate amendment 8, 53,980 clip frames in 331 min.
  - So J2 is about 41 h on the 4070 alone, not 13-20 h.
- **The second GPU.** An NVIDIA GeForce RTX 3060 Ti in a desktop that runs queue jobs only inside
  a daytime run window and stops them when the owner plays a game. Its job venv has the 4070 job
  venv's exact package pins and the same code export.
- **Placement, fixed now:**

  | Deciding game | GPU | Clip frames |
  |---|---|---|
  | Fairport 05.30 | NVIDIA GeForce RTX 3060 Ti | 76,860 |
  | Hilton 06.08 | NVIDIA GeForce RTX 4070 Laptop GPU | 113,620 |
  | Fairport 05.28 | NVIDIA GeForce RTX 4070 Laptop GPU | 107,620 |
  | Lakefront SC Sullivan 06.06 | NVIDIA GeForce RTX 4070 Laptop GPU | 97,040 |

  - One game, not two, goes to the 3060 Ti. A half cannot pause or resume (the chain has no
    checkpoint), so each half there must fit inside one run window. Two games there would take
    three or four windows and finish after the 4070 alone would have.
- **Each game whole on one GPU.** Both halves of a game run on its GPU above. A game moves to the
  other GPU only whole: both halves are re-made there, and the first GPU's outputs for that game
  are set aside and never read.
  - **Fallback, fixed now.** If the 3060 Ti has not pushed both Fairport 05.30 halves when the
    4070 has finished its three games, the 4070 makes both Fairport 05.30 halves. Any 3060 Ti
    half of that game stays in its own GPU output directory. After the fallback is recorded in
    the approval manifest, replay and scoring read both halves from the 4070 directory.
- **What "one GPU" protected still holds** (as in the gate's amendment 8 and its one-GPU-per-fold
  amendment). Every arm on a game reads that game's single `detections.json`, so following
  decisions (E0b to E8, N1) still compare arms on identical candidates. What changes is which
  device made which game's candidates. Pooling adds rows from two devices, the same for every arm.
- **Same computation on both.**
  - The chain code is the gate's (export `73173e03`; its chain code equals the gate checkout's
    `8a71b4a2`, empty `git diff` over `video_grouper/`, `run_pipeline_chain`, `pinned_chain` and
    `render_gate`).
  - The venv's onnxruntime-gpu 1.24.4, av 19.0.2, numpy 2.5.5 and opencv 5.1.0 are asserted.
  - TF32 is off (`NVIDIA_TF32_OVERRIDE=0`; both cards have TF32), so both compute in fp32.
  - The CUDA provider is read from the run log; every chain step must be `ok=True`.
  - The GPU command is the chain's own detect step: pinned B.onnx (`0207b0c1…`), the
    half clip, game.json's polygon and `--stop-after ball_detect`.
  - CPU replay follows the gate's B_selB path. With the detector output copied into a fresh
    work directory, replay the same clip and polygon with the approved game-specific selector,
    `--start-at ball_select --stop-after plan_camera`. No score map is used.
  - The CPU job verifies the detector's `produced_on.json` against the staged clip, game.json,
    sidecar and model pin, and checks the recorded hashes of `field_polygon.json` and
    `detections.json` before replay. Each job replays a complete game using one frozen selector
    and publishes both halves together. Both receipts bind the approved manifest, selector,
    detection receipt and final artifact hashes. S1 waits for the replayed pairs of all four games.
- **The GPU is recorded and checked.**
  - Each half's job names its GPU from the table, and the runner refuses any other device
    (torch's device name) or a driver that changes during the run.
  - The 4070's power mode must read Performance at the start and end of each half. The desktop
    has no such mode; that is recorded as not checked.
  - `produced_on.json` holds the GPU, driver, power mode and load profile beside the bindings
    listed in "J2 and J3 inputs". The CPU replay and the scorer refuse a chain whose recorded GPU
    is not this table's (or the fallback's) for its game.
- **Disclosed difference.** Fairport 05.30's candidates come from another GPU than the other three
  games', all in full fp32, so they differ only in rounding order. This is not measured, and no
  3060 Ti comparison is made (as for 008c's Fairport fold).
- **Rotation.** All four deciding games have `video_rotation` 0 in their `game.json` (read
  2026-12-07). Staging and the runner both refuse any other value, or none.
- **How J2 is implemented (tooling for "J2 and J3 inputs"; no rule there changes).**
  - `training/cli/stage_half_clips.py` cuts each game's halves on the server. It runs
    `render_gate half-clips` from the `73173e03` export, into a new, empty directory. It hashes
    `game.json` and every source segment before the cut and again after it, and refuses a change.
    It copies in game.json and the pinned B.onnx, and writes `sources.json` and
    `SHA256SUMS.txt`.
  - `training/worker/sc_worker/chain_half.ps1` detects one half as one queue job, with the
    guards above and those of "J2 and J3 inputs" (space check, `finally` clean-up, non-zero exits).
    It pushes the polygon and detections with `produced_on.json` last. Each file is pushed
    as `.tmp`, checked by SHA and renamed. The GPU name is a directory under the output root.
  - The worker checks its own copy of B.onnx by SHA. Unlike the gate's Chili halves, no drive
    substitution makes its recorded path the server's. Its identity is the SHA in `produced_on.json`.
- **Approval before replay and scoring.** Confirm the gate's finished `b_arm choose` recipe and
  the published selector hash. Use the selected recipe's Fairport 05.30 fold from that run.
  Train the Fairport 05.28 fold with `selB_run train --exclude` on that game, using the chosen
  recipe's knockouts. Read each Fairport fold's `*.record.json` for the selector SHA and games.
  The Fairport 05.28 output is named `selB_loo_<game_id>.npz` for `current` or
  `selB_window_ko_loo_<game_id>.npz` for `window_ko`. Hilton and Sullivan use the published
  `selector_humanonly_B.npz` and its full training list.
  - Put the three checked selector files beside a JSON approval manifest with `experiment` set
    to `EXP-BALL-82 J2`, `recipe` set to `current` or `window_ko`, and `games` keyed by the four
    deciding game ids. Every entry has `gpu` (exact name), `selector` (basename),
    `selector_sha256` (64 lowercase hex characters) and `training_games` (game ids from the
    training record). Record the approved manifest SHA separately before replay or scoring.
  - `python -m training.cli.replay_half --staged <game staging dir> --detected <GPU output root>
    --out <replay root> --chain-code <73173e03 export> --manifest <approval.json>
    --manifest-sha <approved SHA>` checks both GPU receipts first and writes
    `<replay root>/<GPU name>/<game_id>/<game_id>__h[12]` together.
  - `python -m training.cli.render_gate score-j2 --game-dir <canonical game dir>
    --truth-dir <truth dir> --replay-root <replay root> --manifest <approval.json>
    --manifest-sha <approved SHA> --min-labels <required rows> --out <score.json>` finds the two halves through the same
    approval and verifies their receipts before using the existing renderer's in-frame metric.
- **Times.** The 4070's three games are about 33 h at the measured rate. The 3060 Ti's
  Fairport 05.30 is about 5 h of GPU time. That figure is not measured for the chain: it is
  scaled from `propose`'s speed on the two cards (0.61 against 0.95 s per frame). The first
  half's log replaces it.
- **J3 is unchanged.** It runs on the 4070 when its row in the run order says so.

**Result:** pending.

---

## EXP-BALL-81: a light detector, trained on human labels only, chooses where B looks (pre-declared 2026-12-05, before any run; needs the independent go/no-go review first)

**Question.** YOLOX-Tiny (5.1M parameters, Apache-2.0) costs 5.8x less per pixel than B on the Iris
Xe, and has a published phone-NPU build (EXP-BALL-75, measurement (ii)). Trained on the same human
labels as B, can it pick the tiles B runs on, cheaply enough to cut the hours per game while the
ball stays in the rendered frame?

**Data: B's tile recipe, rebuilt under Mark's exclusion ruling (DECISIONS 2026-12-05 (g)).**
B trained on `cleanlab/tiles_link` (train 5,170 tiles / 2,585 balls, sha256 `b7c9daebcdd4293c...`;
valid 832 / 416, Cleveland Force 05.09, `f5344f5568b4c2c8...`; 3,001 of 3,001 annotations traced
to human-sourced labels, STATUS "B's provenance"). That set contains some of the 22 targets now
excluded from all future training: the 12 Cleveland `__diverge` targets are in its validation
split, others are from Fairport 05.30, Irondequoit 06.04 and Pittsford 05.07. B keeps them,
because it was trained before the ruling; YOLOX must not. So:
- **The tiles are rebuilt** with `detr_arms tiles`, using B's games, validation game, hold-outs
  and label source (`dets_link_k1b6s15m0.7g15_reviewed`, `--direct-labels`).
  - The build goes through `build_reference_label_games`, which drops every row in
    `training/data_prep/excluded_targets.json` explicitly (`TargetExclusions`). Each dropped row
    is logged.
  - The build hard-fails if the list is unusable, a listed row is missing or a match is ambiguous.
    The append-only `ball_labels.jsonl` stores are never edited (DECISIONS 2026-12-05 (g)
    addendum; this replaced the first guard, which hard-failed on presence).
  - It writes `build_manifest.json`: build arguments, the games, the exclusion list's sha256 and
    count with the rows dropped per game, the per-split annotation sha256s and the counts.
- **The trainer checks the manifest.** `train-yolox` refuses a tile set unless:
  - its manifest exists;
  - the manifest's exclusion record (`TargetExclusions.summary`, checked by
    `require_exclusion_record`) names the repository's current list and says rows went through
    it (`applied`). So a set built before a revision of the list, including any set built before
    7bfee491, is refused;
  - the annotation files still hash as the build wrote them.

  `tests/test_detr_arms_manifest.py` covers each refusal. The manifest goes into the checkpoint's
  `meta`.
- **The pins are set at the build.** The rebuild runs on the server after the review's GO, before
  training. Its train and valid sha256s are then written here, in a dated amendment, before
  training starts. A production `train-yolox` refuses unless it gets all four pins: the full
  train and valid sha256s (`--expect-train-sha`, `--expect-valid-sha`) and the exact game set of
  each split (`--expect-train-games`, `--expect-val-games`, compared with the `game_id` inside
  every image record).
- **The list, as of 4621a750:**
  - It has 42 entries: the 22 ball targets, 18 further ball rows and 2 `not_visible` rows (40
    ball rows in all). Its sha256 is
    `225dc5f1...` (it was `1e571e05...` at 7bfee491; a tile set built against any earlier list is refused).
  - Builders drop every listed row, and every final label on a listed frame; a linked pick no
    longer stands in for a dropped verdict. Each drop is logged.
  - The manifest records the per-game counts (rows dropped, final labels dropped, duplicates).
- **So the B comparison is on a smaller dataset than B's.** At most the listed frames' labels are
  missing, and the exact difference is the rebuild's per-game record against B's counts.
  - Cleveland's validation loses its 12, so validation numbers are not comparable
    number-for-number with B's.
  - The decision instrument (whole Spencerport, Mark's labels) is not on the list. The replay
    still runs its truth through the same loader and records the per-game record in
    `<out>.inputs.json`.
- **Train games:** the same 16 as B (Pittsford 05.07 and 06.01, Chili Vortex 05.27,
  Chili 2024.06.20, Fairport 05.28 and 05.30, Western NY Flash 05.30, Irondequoit 06.04, BU15
  Flaitz 06.07, Lakefront 06.07 and 06.10, Hilton 06.08, RNYFC 2024.05.01, NY Rush 2024.05.10,
  Cuyahoga 03.21 and Upper 90 05.10).
- **Gate games, by canonical ID** (`detr_arms.GATE_GAMES`):
  - `tiles` refuses unless each of the three is in `--holdout` exactly once and none is in
    `--games` or `--val`.
  - Every image record carries its `game_id` and frame; identity is never read from the file
    name.
  - The trainers re-check both the manifest's hold-outs and every image's `game_id`.
- **What the manifest binds:**
  - the exclusion record, read once before the build and re-checked after it (the build refuses
    if the list changed while it ran);
  - the sha256 of each game's label-source files;
  - a digest over each split's image files;
  - the annotation sha256s;
  - the tile size;
  - the built game set, which must equal the requested set (a game that yields no labels
    refuses the build instead of vanishing).
- **All three trainers check it.** `train-yolox`, `train-rfdetr` and `train-dfine` all call
  `verify_tile_manifest`. So no future arm can train on a set built before the ruling, including
  `tiles_link`.
- **Done (7bfee491, the provenance audit):** the exclusion is explicit.
  - The listed rows stay in F:'s append-only `ball_labels.jsonl`; the loader drops them for every
    caller.
  - The tile manifest carries the builder's per-game record, and `verify_tile_manifest` checks it.

**Train/serve parity.**
- The checkpoint records its input size (640) and the manifest's tile size (560).
- `YOLOXLabeler` refuses a checkpoint trained at another input. `propose --labeler yolox` refuses
  unless `--tile` equals the trained tile size and `--scale` is 1.
- The labeler refuses crops that are not square and of one size.
- Training and serving both resize 560 to 640 with bilinear interpolation, and both feed BGR
  0-255.
- One difference remains: training reads JPEG (quality 95) tiles, while serving gets decoded
  frames. B was trained the same way.
- Training decodes the tiles from the bytes `verify_tile_manifest` hashed (held in memory), never
  from a second read of the files, and refuses a tile that does not decode to 560 x 560.
- The ONNX / OpenVINO export for the Iris Xe and the phone NPUs is a later, separate step, with
  its own parity check before any device-hour figure is final.

**Outputs bound to their inputs.**
- `train-yolox`:
  - refuses a non-empty `--out`;
  - writes `best.pth` atomically, as a temp file then `os.replace`;
  - finishes with a completion record (`train_log.json`: `complete`, `best_sha256`,
    `stopped_by_time_cap`, and every input hash).
- `YOLOXLabeler` loads only a checkpoint whose bytes hash to that record.
  - It refuses a `partial` run (a `--max-images` smoke subset or one stopped by the time cap,
    i.e. an unfinished schedule) unless `--allow-partial-checkpoint` is given.
  - That choice is written into the dump's producer record, and the replay refuses such a dump
    for any decision.
- `propose` writes a producer record beside its dump (`.meta.json`: labeler, weights sha256,
  arguments).
  - It refuses to resume under a different producer.
  - It truncates a frame cut off mid-write before resuming, including a final line cut off
    mid-JSON. A corrupt line among finished frames refuses.
  - A dump with no record (an older gate dump) can still be resumed, but it is marked
    `legacy_resumed` with no producer. It is never certified as this run's.
  - It marks the dump complete only when every requested frame is present, with the file's
    sha256.
- **Amended 2026-12-06, after the independent review's NO-GO at 20afae80, before any run:**
  - a proposal dump is certified complete only if it holds exactly the requested frames, row by
    row: one `_frame` marker per frame, each marker's `n` equal to the rows before it, every row
    of that frame and of a segment of this game, no trailing rows (`check_proposal_rows`);
  - its record binds the frame list's sha256 and `game.json`'s sha256;
  - a fresh dump can be resumed (the resume check compared `legacy_resumed` on one side only),
    and a finished dump whose bytes changed since its record is never resumed;
  - RF-DETR and D-FINE dumps now carry a producer record too (weights sha256, variant, floor,
    device, tile).
- `tile_policy_sim --lowres` needs `--expect-lowres-weights-sha` (the trained checkpoint's
  sha256, set here once training finishes) and `--expect-grid 4`. It refuses a proposal dump
  that:
  - was not made with `--frames active --stride 4 --ko-guard-s 15`, no bursts and no frame cap,
    or against another `game.json`;
  - does not hold exactly that frame grid (`check_proposal_rows` against `active_grid`);
  - has no completion record;
  - is `legacy_resumed`, or has no producer;
  - was not made by `yolox` with that checkpoint, or was made by a partial checkpoint;
  - is of another game, or has changed since.
- `tile_policy_sim` also:
  - refuses if `--out`, `<out>.complete.json` or `<out>.inputs.json` already exists;
  - with `--expect-grid 4` (every decision run), binds B's `--cands` to its expected files
    (`--expect-cands-sha`, one sha256 per file) and every source to the declared frame grid
    (the in-play halves at stride 4; frames outside them are dropped and logged, a missing or
    extra in-play frame refuses), so a truncated B dump cannot shorten the game;
  - hashes `game.json`, each clip's metadata (one clip per half, of this game) and the selector
    from the bytes it reads; in-frame scoring refuses without `--selector` (no default);
  - reads policy rows only from finished runs of this game (each file's `.complete.json` must
    name its bytes);
  - writes `<out>.inputs.json` with the sha256 of every input, after the run, then
    `<out>.complete.json` last.
- Scoring truth is `src: human` rows only. Spencerport's file also holds 82 `src: autocam` ball
  rows; see the EXP-BALL-75 amendment.

**Limitations.**
- B's `tiles` command line is in the audited copy of `cleanlab/chain2.ps1` (sha256 `292eea54...`,
  EXP-PROV-1 evidence): `--human-src human --direct-labels --base-stride 1`, the 17 games of
  `games_multi.txt` plus Cleveland in `--games`, `--val` Cleveland, five hold-outs, and the
  builder's defaults otherwise. The rebuild uses the same, except:
  - Kenmore 2024.10.13 is left out: its linked file was empty and it gave B no tile (B's tiles
    hold 16 games, checked on `tiles_link`), and the builder now refuses a game that yields no
    labels;
  - the hold-outs add Niagara Falls 07.12 and Chili Vortex 07.06, the two gate games B's list
    did not name.
- **The window credit is approximate (review finding 5).** A full-band dump merges candidates
  across overlapping tiles before saving them, so it does not record which tile produced each.
  The replay credits a candidate to any selected tile containing its centre. The error can go
  either way (amended 2026-12-06, review round 2). In an overlap, a confident detection from a
  tile that was not run can be credited to a selected neighbour, where the run tile would have
  given a weaker one or none; this favours windows. In the other direction, the full-frame dump
  keeps only the top 20 candidates per frame across all tiles, so a ball that a selected tile
  alone would have kept can be cut by stronger candidates elsewhere; this disfavours windows.
  Full frame and every arm share the same dump; the first error is confined to overlap strips
  (64 px of each 560 px tile), the second to frames with more than 20 candidates.
  It is reported beside every adopted setting; per-tile dumps would remove it and are not
  made.
- **The device hours other than the Iris Xe are extrapolations.** The proposal pass's cost is
  16 B-tile units, measured as a ratio on the Iris Xe. The GTX 1060, X Elite and 8 Gen 3 hours
  apply the same ratio. They are reported as such.
- **Decoding.** The YOLOX dump decodes with `--no-hwaccel` (software only), so no decoder
  fallback can occur. B's dumps used hardware decoding with a software fallback. The YOLOX
  dump only chooses tiles; it never supplies the candidates that are scored.
- `train-rfdetr` hands the tile directory to the rfdetr library, which reads the files itself.
  The manifest is verified first, but not on the same read.
- B's own candidate dumps (gate items 008d and 008e, running now on the older code) have no
  producer record. They are checked by frame coverage only.
- Other tools load `ball_labels.jsonl` without a source filter (the review gate's list):
  - `clean_label_proposals --frames grid` (frame choice);
  - `gt_near_far`;
  - `validate_tracker`;
  - `replay_fullgame`.

  No number in this experiment comes from them: the dumps use the in-play stride frames, and
  scoring is `tile_policy_sim`, which now filters. The gate scores from its truth set's own
  labels, not from this file.
- The gate's truth (`render_gate` and `tile_policy_sim --truth-labels`) comes from
  `render_gate truth-set`: uniform in-play frames with no hint, which a person labels fresh in a
  separate set. Its loader (`render_gate.load_truth_set`) applies the exclusion list too
  (corrected 2026-12-06, review round 3; this line said it did not). No truth set is on the list
  (DECISIONS 2026-12-05 (g), overnight addendum).

**Model and training (`detr_arms train-yolox`).**
- Init: the official COCO `yolox_tiny.pth` (YOLOX release 0.1.1rc0, sha256 `9de513de589ac98b...`).
  Every tensor except the 80-class head branch is loaded.
- One class, ball. The 560 px tiles are resized to a 640 input.
- Augmentation: HSV jitter and horizontal flip. Mosaic and mixup are off, because they shrink or
  blend a 4-8 px ball.
- Optimiser, as YOLOX's recipe: SGD (lr 0.01 per 64 images), quadratic warm-up over 5 epochs (at
  least 1,000 steps), cosine decay, EMA. 40 epochs, batch 16, capped at 240 min.
- **Checkpoint criterion** (amended 2026-12-05 ~23:55, before any run, on the review gate's
  finding that recall at 0.3 over positives alone rewards a model that fires everywhere).
  The best EMA epoch is the one with the highest validation recall at a fixed false-fire
  budget, computed as follows:
  - Take each negative validation tile's top score.
  - The threshold `t` is the lowest at which at most 10% of the negative tiles have any
    detection >= `t`.
  - Recall is then the share of validation balls with a detection >= `t` within 8 px. That is
    Euclidean distance in tile pixels from the ball's centre; it was a square window before this
    amendment.

  Recall at 0.3 and `t` are logged alongside, for information only (`val_recall_at_budget`,
  `val_recall_at_0.3`, `budget_threshold` in `train_log.json`).
- Input: BGR 0-255 with no mean or std, as the COCO weights expect. Checked on real tiles: the
  untouched COCO model's median top score is 0.87 this way and 0.02 with the legacy
  normalisation.
- Hard stops: a non-finite loss, a non-finite validation output, or more than half the
  validation tiles' top detection lying outside the tile (divergence).
- **No CPU fallback.** YOLOX 0.3.0 catches a CUDA out-of-memory error during target assignment
  and retries on the CPU. `train-yolox` refuses that retry (`_forbid_cpu_assignment`).
- **The time cap.** It is checked before every training step, so no step starts past it, and
  again after each epoch's validation (amended 2026-12-06, review round 2): a run whose last
  step or validation ends past 240 min is capped, even on its final epoch. A capped run writes
  its record as `partial` and exits non-zero; the labeler refuses that checkpoint. The
  after-validation check has no unit test (the trainer needs YOLOX, not installed in CI).
- The log keeps the exact threshold and recall, and the counts behind them (positives hit,
  positives, negatives firing, negatives), beside the rounded figures.
- Runs in its own venv on the server (`yolox==0.3.0 --no-deps` plus loguru, thop, tabulate on the
  gate's torch 2.14 cu126), never the gate's venv.

**GPU cost on the 1060 (estimates; measured in the run).**
- Tile rebuild (decode and crop, CPU): about 1 h, before training.
- Training: about 2-3 h (about 15 GFLOPs forward per 640 image, about 5,170 images per epoch). The first
  epoch's minutes are logged, and the 240-min cap holds regardless.
- Candidate dump, whole Spencerport at stride 4 (17,450 active-play frames, 60 tiles each;
  `clean_label_proposals propose --labeler yolox`): about 3-4 h, decode included.
- Both run only after the gate frees the GPU (after B's verdict, about 12:30 12-08). Nothing enters
  the gate queue before that.

**Third-party downloads, pinned (all fetched once, on the GPU server, into its own venv).**

| what | exact source | sha256 | licence |
|---|---|---|---|
| COCO YOLOX-Tiny weights | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth | `9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0` | Apache-2.0 (YOLOX repository LICENSE) |
| `yolox==0.3.0`, installed `--no-deps` (PyPI has only the sdist) | yolox-0.3.0.tar.gz | `1b8ee68846434408c40074f0806259fe3b9387181e562dbc435ea666533d8d08` | Apache-2.0 |
| `loguru==0.8.0` | loguru-0.8.0-py3-none-any.whl | `e0fba09d6f76ba2d2f4bd1757122942f5a670c702e988b5efaeab99dacba0069` | MIT |
| `thop==0.1.1.post2209072238` | thop-0.1.1.post2209072238-py3-none-any.whl | `01473c225231927d2ad718351f78ebf7cffe6af3bed464c4f1ba1ef0f7cdda27` | MIT |
| `tabulate==0.10.0` | tabulate-0.10.0-py3-none-any.whl | `f0b0622e567335c8fabaaa659f1b33bcb6ddfe2e496071b743aa113f8774f2d3` | MIT |
| `win32-setctime==1.2.1` (loguru's Windows dependency; added 2026-12-06, review round 2) | win32_setctime-1.2.1-py3-none-any.whl | `a9edc685b35414bec69392c866ed82456ad125ac4a6a4b703ec1d8b462d4f477` | MIT |
| `colorama==0.4.6` (loguru's Windows dependency; added 2026-12-06) | colorama-0.4.6-py2.py3-none-any.whl | `4f1d9991f5acc0ca119f9d443620b77f9d6b33703e51011c16baf57afb285fc6` | BSD-3-Clause |
| `av==19.0.2` (the gate venv's version; step 4 decodes with it; added 2026-12-06, review round 3) | av-19.0.2-cp312-abi3-win_amd64.whl | `3ce5a1d7b916d13c16ac58f1756f0fee4af2d53f02bc1403e18550b50d375a22` | BSD-3-Clause |

- The install is `pip install --require-hashes` against these.
- torch, torchvision, numpy and opencv are the gate venv's versions (torch 2.14.1+cu126,
  torchvision 0.29.1+cu126, numpy 2.5.5, opencv-python-headless 5.1.0.95; read 2026-12-06), not
  newly chosen. The install is `pip install --require-hashes --no-deps --no-build-isolation`
  after them (yolox builds against the installed torch).
- Before training, an import check of every module steps 3 and 4 load, in this venv, with the
  repository on PYTHONPATH:
  `$py -c "import training.cli.detr_arms, training.cli.clean_label_proposals, av, yolox; from training.data_prep.segment_decode import iter_frames_from_segments; from training.data_prep.warped_dataset import apply_display_rotation"`
  then `Must`. Checked locally on 2026-12-06 in a copy of this venv built from these pins with
  CPU torch 2.14.1.
- The weights' sha256 is checked by `train-yolox` and written into the checkpoint's `meta`.

**Run order on the server, after the review's GO and after B's gate verdict frees the GPU
(added 2026-12-06; rewritten 2026-12-06 after the review's NO-GO at 20afae80, before any run).**
Every command is written out with every flag. Each step hard-fails on a guard; none is skipped.
`$py` is the soccer-cam venv's python (steps 1, 2 and 5) or the YOLOX venv's (steps 3 and 4);
`$C` is `G:\pipeline_work\test\cleanlab`; `$Y` is `G:\pipeline_work\test\yolox`.

0. **Frame counts of the decision and confirmation games (CPU, demux only; added 2026-12-06,
   review round 3).** Spencerport, Niagara Falls and Chili Vortex are held out of the tiles
   build, so its pre-step does not cover them. Before anything else:

   ```
   $py -m training.cli.detr_arms frame-counts --out $C\frame_counts_decision_games.json
     --game-dirs 'F:\Heat_2012s\2026.05.31 - vs Spencerport gold 2 (away)'
                 'F:\Heat_2012s\2026.07.12 - vs Niagara Falls Soccer Club (away)'
                 'F:\Heat_2012s\2026.07.06 - vs Chili Vortex (away)'
   ```

   It refuses, naming every mismatched segment, unless each clip's frame count is game.json's.
1. **Re-link with verdicts (CPU, minutes), for each of the 16 training games.** The pins are in
   `training/experiments/exp_ball_81_relink_pins.tsv`. They were read on the server on 2026-12-06,
   and every proposal file and review-set file equals its audited copy in `prov_audit` (0
   differences over 16 proposal files and 32 sets).

   ```
   $py -m training.cli.clean_label_proposals link --props $C\out\multi\<game>.jsonl
     --game-dir <the game's video dir> --out $C\dets_link_k1b6s15m0.7g15_verdicts\<game>.jsonl
     --min-k 1 --min-backed 6 --static-px 15 --min-moving-frac 0.7 --ko-guard-s 15
     --verdicts D:\training_data\far_label\<game>__cleanlink_play
                D:\training_data\far_label\<game>__cleanlink_nearmid
     --expect-props-sha <props_sha256>
     --expect-set-sha <game>__cleanlink_play=<play_set_sha256>
                      <game>__cleanlink_nearmid=<nearmid_set_sha256>
   ```

   `link` refuses on a hash mismatch, a frame with two verdicts, a verdict for a frame the set
   never queued, a set whose clip is of another game, or any unreviewed label. It writes the file
   atomically, then `<game>.jsonl.link.json` (the file's, the proposals' and the sets' sha256s).
   Cleveland gets an empty `<game>.jsonl` (its validation targets are its human GT only, as in B's
   chain). The label counts are reported against the old directory for information; the guards
   above, not that comparison, decide.
2. **Frame-count pre-step, then rebuild the tiles (CPU, about 1 h).** First, the same command
   with `--frame-counts-only` (added 2026-12-06, review round 3): it demuxes every segment of
   every game the build uses (no decode, no GPU) and refuses, naming every mismatch, unless each
   clip's frame count is game.json's. Its output, `$C\tiles_link_verdicts.frame_counts.json`,
   is part of the record. Strict decoding refuses a mismatched segment anyway; this finds it
   before the build. The build repeats the check and stores the counts in its manifest
   (`segment_frame_counts`).

   ```
   $py -m training.cli.detr_arms tiles --roots F:/Heat_2012s F:/Flash_2013s
     --detections-dir $C\dets_link_k1b6s15m0.7g15_verdicts --human-src human --direct-labels
     --base-stride 1 --max-per-game 2500 --neg-per-frame 1 --min-box 8
     --games flash__2024.05.01_vs_RNYFC_away flash__2024.05.10_vs_NY_Rush_away flash__2026.03.21_vs_Cuyahoga_Valley_SA_home flash__2026.05.10_vs_Upper_90_FC_home heat__2024.06.20_vs_Chili_away heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28 heat__2026.05.27_vs_Chili_Vortex_away heat__2026.05.28_vs_Fairport_away heat__2026.05.30_vs_Fairport_away heat__2026.05.30_vs_Western_NY_Flash_away heat__2026.06.01_vs_Pittsford_Mustangs_away heat__2026.06.04_vs_Irondequoit_away heat__2026.06.07_vs_BU15_-_Flaitz_away heat__2026.06.07_vs_Lakefront_SC_home heat__2026.06.08_vs_Hilton_Heat_Flaitz_away heat__2026.06.10_vs_Lakefront_SC_away flash__2026.05.09_vs_Cleveland_Force_SC_White_home
     --val flash__2026.05.09_vs_Cleveland_Force_SC_White_home
     --holdout heat__2026.05.31_vs_Spencerport_gold_2_away heat__2026.05.31_vs_West_Seneca_Sc_away_14.40 heat__2026.06.06_vs_Fairport_away heat__2026.06.06_vs_Lakefront_SC_Sullivan_away heat__2026.06.15_vs_Irondequoit_away heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away heat__2026.07.06_vs_Chili_Vortex_away
     --expect-link-pins <checkout>\training\experiments\exp_ball_81_relink_pins.tsv
     --expect-link-recipe min_k=1,min_backed=6,static_px=15,min_moving_frac=0.7,ko_guard_s=15
     --out $C\tiles_link_verdicts
   ```

   `tiles` refuses a linked file without its matching `.link.json`, or a label source that
   changed during the build. With the two `--expect-link-*` flags (added 2026-12-06, review
   round 2) it also refuses a record from other proposals, other review sets or another link
   recipe, and a set of linked games other than the 16 pinned ones. Its train and valid annotation sha256s are then written here, in a
   dated amendment, before step 3.
3. **Install the pinned venv** (`pip install --require-hashes`, the table above), then **train**:

   ```
   $py -m training.cli.detr_arms train-yolox --device cuda --tiles $C\tiles_link_verdicts
     --out $Y\run1 --coco-init $Y\yolox_tiny.pth
     --expect-init-sha 9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0
     --input 640 --epochs 40 --batch 16 --lr-scale 1.0 --warmup-epochs 5 --max-minutes 240
     --precision bf16
     --expect-train-sha <step 2's train sha256> --expect-valid-sha <step 2's valid sha256>
     --expect-train-games flash__2024.05.01_vs_RNYFC_away flash__2024.05.10_vs_NY_Rush_away flash__2026.03.21_vs_Cuyahoga_Valley_SA_home flash__2026.05.10_vs_Upper_90_FC_home heat__2024.06.20_vs_Chili_away heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28 heat__2026.05.27_vs_Chili_Vortex_away heat__2026.05.28_vs_Fairport_away heat__2026.05.30_vs_Fairport_away heat__2026.05.30_vs_Western_NY_Flash_away heat__2026.06.01_vs_Pittsford_Mustangs_away heat__2026.06.04_vs_Irondequoit_away heat__2026.06.07_vs_BU15_-_Flaitz_away heat__2026.06.07_vs_Lakefront_SC_home heat__2026.06.08_vs_Hilton_Heat_Flaitz_away heat__2026.06.10_vs_Lakefront_SC_away
     --expect-val-games flash__2026.05.09_vs_Cleveland_Force_SC_White_home
   ```
4. **Dump the Spencerport candidates (GPU, 3-4 h):**

   ```
   $py -m training.cli.clean_label_proposals propose --labeler yolox --weights $Y\run1\best.pth
     --game-dir 'F:\Heat_2012s\2026.05.31 - vs Spencerport gold 2 (away)'
     --frames active --stride 4 --ko-guard-s 15 --burst 1 --grid-anchor segment
     --tile 560 --overlap 64 --scale 1 --floor 0.05 --top-k 20 --no-hwaccel --device cuda
     --no-tf32 --expect-weights-sha <step 3's best_sha256>
     --out $Y\spc_active_s4_yolox.jsonl
   ```
   `--device cuda` (added 2026-12-06, rehearsal): the YOLOX labeler takes `--device` like
   rfdetr and dfine, and propose refuses unless the model's parameters are on the GPU; the
   producer record stores where they are. Without it the labeler refuses a machine with no
   CUDA device (never a silent CPU fallback).
   The output must not exist beforehand: a dump without a producer record is never resumed
   (`--allow-legacy-resume` is not passed). B's 1120 and 1680 px dumps add `--device cuda
   --expect-weights-sha dd4b2c01f09d0cb96e673b935769ecec846a9ee04a2ca5f83754f74697cba839`
   (`gate\B_final\checkpoint_best_ema.pth`, read 2026-12-06); propose refuses unless the
   model's parameters are on the GPU.
   rfdetr 1.12.1 keeps the model on the CPU until its first prediction (its own
   `_build_model_context` docstring), so the labeler makes one throwaway prediction on a blank
   image before any dump frame, then checks the device by type (`cuda:0` is cuda) and records
   it. It also refuses a checkpoint rfdetr reports as loaded only partly, a half with no frame
   past the kickoff guard, a tile batch with a missing result, and a decoded frame whose size
   is not the tiles' (amended 2026-12-06, deploy review round 2). Checked locally with the real
   rfdetr 1.12.1 on the CPU on one Spencerport frame: `--device cuda` refused before any frame
   with no output; `--device cpu` recorded `cpu` and wrote exactly one frame marker.
   With weights given, the loaded network must also hold exactly the checkpoint's `model` state
   (same keys, every tensor equal; `check_loaded_state`), which does not depend on logging; the
   log check stays as a second guard, with the rf-detr logger's level, `disabled` flag and any
   global `logging.disable` lifted for the load. B's checkpoint passes (488 keys, all equal; read
   locally with rfdetr 1.12.1, 2026-12-06). Two human-marked first halves are refused, and
   strict decoding refuses a clip whose frame count is not game.json's (round 3).
   **The frame grid (amended 2026-12-06 ~01:30, before any run).** B's gate chain samples
   every 4th frame of each half's clip, and the clip starts at the first frame of the segment
   holding the kickoff (`ball_detect`: clip frame % 4 == 0). `--frames active` started the
   stride at the guarded kickoff instead. On Spencerport the two differ by one frame in the first
   half (gate chain 3688, 3692, ...; `active` 3685, 3689, ...) and agree in the second, so the
   replay's exact-grid check would have refused every decision run. `--grid-anchor segment`
   gives the gate chain's phase; every whole-game dump of this experiment (YOLOX here; B's 1120
   and 1680 px dumps, gate items 008e and 008d) uses it, and the replay checks it
   (`--grid-anchor segment`, its default, recorded in each dump's arguments).
5. **Replay and decide (CPU), every command exactly (rewritten 2026-12-06, review round 3).**
   `$py` is the soccer-cam venv; `$G` is `G:\pipeline_work\test\gate\chain\B`; `$R` is
   `$Y\replay`; `$SPC` is `'F:\Heat_2012s\2026.05.31 - vs Spencerport gold 2 (away)'`;
   `$H1`/`$H2` are `$G\heat__2026.05.31_vs_Spencerport_gold_2_away__h1`/`__h2`;
   `<h1sha>,<h2sha>` are the two detection files' sha256s and `<best>` is step 3's
   `best_sha256`, both written here in a dated amendment before this step; `<selsha>` is the
   sha256 of B_selB's selector (`selB\selector_humanonly_B.npz`, the steward's human-only
   selector; never v7, which DECISIONS excludes), recorded the same way. `$COMMON` is:

   ```
   --game-dir $SPC --cands det:$H1\detections.json@0,$H2\detections.json@40900
   --expect-grid 4 --ko-guard-s 15 --grid-anchor segment --expect-cands-sha <h1sha>,<h2sha>
   ```
   and `$LOWRES` is `--lowres props:$Y\spc_active_s4_yolox.jsonl --expect-lowres-weights-sha <best>`.

   ```
   5a $py -m training.cli.tile_policy_sim $COMMON --out $R\tracked.jsonl
   5b $py -m training.cli.tile_policy_sim $COMMON $LOWRES --lr-modes replace_sweeps every_frame
        --lr-ps 1 3 6 --lr-confs 0.1 0.25 --lr-pfulls 10 1e9 --lr-propose-only --lr-cost 16
        --policies-from $R\tracked.jsonl --policies-n 10 --out $R\proposal.jsonl
   5c $py -m training.cli.tile_policy_sim $COMMON $LOWRES --recall-by-size --out $R\ceilings.jsonl
   5d $py -m training.cli.tile_policy_sim $COMMON $LOWRES --lr-propose-only --lr-cost 16
        --inframe-policies $R\tracked.jsonl $R\proposal.jsonl --inframe-n 40
        --selector <selB selector> --clip-meta $H1\gate_clip.json $H2\gate_clip.json
        --inframe-work $R\inframe_work --out $R\inframe.jsonl
   5e $py -m training.cli.tile_policy_sim decide --ceilings $R\ceilings.jsonl
        --proposals $R\proposal.jsonl --inframe-rows $R\inframe.jsonl
        --expect-selector-sha <selsha> --decision $R\decision.json
   ```

   `decide` applies the frozen rules below to the three finished stages and writes
   `decision.json`. It refuses unless every stage has its completion record, all were run on
   the same game, gate-chain files, YOLOX checkpoint, grid and kickoff guard, and the in-frame
   step used the pinned selector. K1 reads exactly one `band far, input_px all` ceiling row for
   source `B` and one for `yolox` (both at 560 px tiles) and stops if either is absent. K3 and
   Adopt read the in-frame rows' own `iris_s_raw` and `tiles_raw` (no join). The decision is
   the record's `stopped_by` or its `adopted` setting. `decide` writes the record and then
   exits 0 if it adopts a setting, or 3 if a rule stopped the experiment. 1 or 2 is a refusal
   or an argument error. The run order branches on that exit code, never on a JSON field
   (amended 2026-12-06, review round 4).
6. **Confirmation on Niagara Falls and Chili Vortex (only if 5e exited 0).** For each game `<G>` (its dir `$GD`, its gate-chain dirs `$G\<G>__h1`/`__h2`, its
   second half's offset `<off2>` from its game.json): step 4's command with `--game-dir $GD
   --out $Y\<G>_active_s4_yolox.jsonl`, then

   ```
   $py -m training.cli.tile_policy_sim --game-dir $GD
     --cands det:$G\<G>__h1\detections.json@<off1>,$G\<G>__h2\detections.json@<off2>
     --expect-grid 4 --ko-guard-s 15 --grid-anchor segment --expect-cands-sha <its two sha256s>
     --lowres props:$Y\<G>_active_s4_yolox.jsonl --expect-lowres-weights-sha <best>
     --lr-propose-only --lr-cost 16 --inframe-settings $R\decision.json
     --selector <selB selector> --clip-meta $G\<G>__h1\gate_clip.json $G\<G>__h2\gate_clip.json
     --inframe-work $R\<G>_work --out $R\confirm_<G>.jsonl
   $py -m training.cli.tile_policy_sim confirm --decision $R\decision.json
     --inframe-rows $R\confirm_<G>.jsonl
   ```

   `--inframe-settings` replays exactly `decision.json`'s two settings, full frame and the
   adopted one, with no tracker step and no re-selection. `confirm` refuses rows not replayed
   from that record, and reports `confirmed` only if the adopted setting is within 2 points of
   that game's full frame overall and in every band. It exits 0 if confirmed, 3 if not, and
   1 on a refusal. An exit of 3 on either game fails the experiment. The gate chain's files for both games come from gate item 010 (`gate_run.py B`
   runs all three gate games).

   **Local rehearsal of steps 0-6 (2026-12-06, at 56978ece, before any run).** Every command
   above was run as written, in its own venv, on a small synthetic fixture with the real file
   formats: six games of 2x600 frames at 3840x1080 (Spencerport's field outline, halved), a
   moving white ball, review sets made by `review-set` with stand-in verdicts, and the three
   held-out games under their real ids (the tiles build requires them). Exit codes: step 0: 0;
   step 1 (both train games): 0, 0; step 2 frame counts, then tiles: 0, 0; step 3 install,
   import check, train: 0, 0, 0; step 4 (Spencerport id): 0; 5a-5e: 0 each; step 6 on the
   real decision record: 1, refusing it as not adopting (correct; the plan runs step 6 only
   on an adopting record); step 6 replay and `confirm` on a copy of that record with a
   proposal setting forced in as adopted (marked synthetic): 0, 0, with exactly the two
   settings replayed and `confirmed: false`. Step 4 on the Niagara and Chili ids passed (0)
   at ebad84c5 and cf33f856.
   Deviations, this PC having no GPU and about 4 GB to spare: step 2 decoded in software;
   steps 3 and 4 ran with `--device cpu`; step 3 ran batch 2, 2 epochs, 1 warm-up epoch.
   Three fixture versions stopped at K3, K2 and K1 in turn, so each stop and step 6's refusal
   ran for real. Not covered, and the guard for each: CUDA placement (`require_device`); GPU
   memory at batch 16 (an out-of-memory error exits non-zero, nothing is published); 40
   epochs (the 240-min cap marks the run partial, which the labeler refuses); hardware decode
   (strict decoding refuses a short result); real data volume and time.
   Found and fixed: the one-class tile detector's labeler had no `--device` (step 4 now passes `--device cuda`).

   **Amended 2026-12-06 (review round 2), before any run.**
   - `--expect-cands-sha` takes B's two gate-chain files in order (`det:<h1>@0,<h2>@40900`).
     Each file's `@offset`, frame count and stride must be its half clip's (the first frame of
     the kickoff's segment; the segments up to half-time; stride 4), checked against game.json.
     Half 1's file, read on the server: `n_frames` 40900 (its 7 segments), stride 4, frames
     0, 4, ..., 40896.
   - **Step-5 precondition, both halves: the decoded frame count.** Each gate-chain file's
     `n_frames` is the count of frames the detector decoded from its clip (`ball_detector.py`,
     `n_frames = idx + 1` per decoded frame). Every decision run refuses a file whose count is
     not its clip's segment total in game.json (h1 and h2: 40900 each), and refuses one whose
     in-play frames are not exactly the declared grid (`grid_check`). A clip that lost or
     gained a frame in decoding therefore stops the replay; it is not a one-off check.
   - Each `--clip-meta` record must equal the one game.json defines (`render_gate.
     half_clip_metas`: play range, segments, first offset, frame count). Half 1's record on the
     server equals it (play 3385-38398, offset 0, 40900 frames, 7 segments); half 2's expected
     record is play 44912-79689, offset 40900, 40900 frames, 7 segments.
   - Tracker-step ties break on the setting's own values as sorted JSON, never on measured
     results.
   - The in-frame shortlist takes the 40 cheapest qualifying B-only settings and, separately,
     the 40 cheapest qualifying proposal settings, so K3 always has its B-only reference. The
     in-frame step therefore scores up to 81 settings, not 41.
   - The selector is read once: the bytes hashed are the bytes the selection loads.
   - A proposal row whose local frame index lies outside its segment is refused (it would
     alias a frame of the next segment).

**Amended 2026-12-06 (review round 4): the device and the precision, before any run.**
- **Device.** The GPU steps (3, 4 and 6) run on one device, the RTX 4070 Laptop GPU, for every
  model-producing step; the CPU steps (0, 1, 2 and 5) stay on the GPU server, which holds the
  video and the gate-chain files. The device text below (venv, paths, data movement) replaces
  "Where and how much" for those three steps; the replay's inputs are unchanged.
- **Precision, by Mark's standing rule (fastest settings for the hardware, tolerance-checked;
  what ships is a portable fp32 export).**
  - Training (step 3): `--precision bf16`. The training forward and loss run under bf16 autocast
    with TF32 on. Validation runs outside autocast, so the checkpoint choice is made at fp32
    (TF32 matmul aside), and the saved EMA weights are fp32. The mode, the torch version and
    the GPU are written into the checkpoint's `meta.precision`. `--precision fp32` turns TF32
    off for matmul and cuDNN, since cuDNN allows TF32 by default on this card. There is one
    trained arm (YOLOX), so every arm trains the same way.
  - Tolerance check, before step 3, same tiles, init, seed and flags except these:
    `--epochs 5 --warmup-epochs 5 --max-minutes 60`, once with `--precision fp32` (`--out
    $Y	ol_fp32`) and once with `--precision bf16` (`--out $Y	ol_bf16`). bf16 passes if both
    runs complete with finite losses, and at epoch 5 its `val_recall_exact` is at most 0.03
    below fp32's, and its mean training loss is within 5% of fp32's. Both are read from each
    run's `train_log.json`. If either test fails, step 3 runs with `--precision fp32`, and the
    record says why. The two short runs' checkpoints are never used. Step 4 accepts only step
    3's pinned `best_sha256`.
  - Candidate dumps (steps 4 and 6): full fp32, with `--no-tf32` and no autocast. These dumps
    are the experiment's measurement of the tile-picker as it would ship (an fp32 export). K1
    compares their candidates with B's fp32 gate-chain candidates at the 0.05 floor, and the
    policy cuts at conf 0.1 and 0.25. Reduced precision moves scores near those cuts, so it
    would change a comparison the experiment depends on. The replay refuses a dump whose
    recorded arguments lack `no_tf32` (`lowres_args_problem`).
- **K1 on the same labels.** `decide` now also refuses unless B's and YOLOX's far-band rows have
  the same label count `n`. Both sources sit on the same grid, so the counts should already be
  equal. If they ever differ, the two shares would be over different label sets.
- **One input set across the replay stages.** 5b reads 5a's rows, and 5d reads 5a's and 5b's.
  Each such read now checks the earlier file's `.inputs.json` against the running stage. It
  refuses unless the earlier stage had the same game.json bytes, gate-chain files
  (`expect_cands_sha`), grid, grid phase and kickoff guard, and, if that stage read a low-res
  dump, the same checkpoint (`prior_inputs_problem`). `decide` already checks the three
  finished stages it reads (round 3 should-fix 4).

**The device text (2026-12-06, review round 4, before any run).**

Every model-producing step runs on one device, JARED-LAPTOP's NVIDIA GeForce RTX 4070 Laptop GPU
(compute capability 8.9, 8 GB, driver 591.66, power mode Performance, fan mode 3). Nothing EXP-81 produces
comes from another GPU. If the laptop becomes unavailable, the experiment waits; it does not move
part-way to another GPU.

- **Steps on the 4070:** step 3 (train-yolox) and the GPU dumps: step 4 (Spencerport) and step 6
  (Niagara Falls and Chili Vortex, only if a setting is adopted).
- **Steps that stay on the server** (CPU; they need F: or G:): steps 0 (frame counts), 1 (re-link),
  2 (frame-count pre-step and the tile rebuild) and 5 (replay and decide).

**Venv.** Its own venv, `C:\sc-worker\venvs\<sha8>` on the laptop, where `<sha8>` is the checkout's
commit. It is never `C:\sc-worker\venv`, which the gate's other laptop jobs use.
- Built in two layers, both `uv pip install --require-hashes`:
  1. The gate venv's versions, each pinned by the sha256 its index publishes for this platform
     (cp313, win_amd64), read 2026-12-06:

     | wheel | sha256 |
     |---|---|
     | torch-2.14.1+cu126-cp313-cp313-win_amd64.whl (download.pytorch.org/whl/cu126) | `92d0ae66f10ae9dfaaf85d684d6794a3d6ca4ed938dcfaa25e94c54cff3764eb` |
     | torchvision-0.29.1+cu126-cp313-cp313-win_amd64.whl (same index) | `62ac510088a541bfe1a4abefe0c963c973199aa93b900ba165798887e4485b70` |
     | numpy-2.5.5-cp313-cp313-win_amd64.whl (PyPI) | `e0608d1585557b68dcb6a70a41654f7536567960afad79d91752d2863b242b68` |
     | opencv_python_headless-5.1.0.95-cp37-abi3-win_amd64.whl (PyPI) | `2fd11ce2e88feb28869ad5762a31546ce0062e7c55c130c425ccd3918a19e4fa` |

     `--require-hashes` needs a hash for every package, so layer 1 installs from a lock that
     `uv pip compile --generate-hashes` makes from these four pins: their transitive
     dependencies (pillow, sympy, networkx, jinja2, fsspec, filelock and others) are pinned by
     version and sha256 too. The lock is committed as
     `training/experiments/exp_ball_81_base.lock.txt` (sha256 `64b3c22268626f03…`), and its sha256 goes
     into the run record with the venv's `uv pip freeze`.
  2. The table above (yolox 0.3.0 sdist, loguru, thop, tabulate, win32-setctime, colorama,
     av 19.0.2), `--no-deps --no-build-isolation`, after layer 1.
- Then the import check exactly as written in step 3, with the checkout on PYTHONPATH.
- Python is 3.13.12 (`C:\Python313`), as on the server. av 19.0.2's wheel is abi3 (cp312+).

**Data movement: server to laptop, every file checked.**
- **Tiles:** `$C\tiles_link_verdicts` is copied to `C:\sc-worker\exp81\tiles_link_verdicts`.
  - The copy is checked against a per-file sha256 list written on the server after step 2.
  - train-yolox re-checks the build manifest's annotation sha256s, and the four pins, as written.
- **Video for each dump:** each game dir's segments, game.json and `media_sha256.jsonl` go to
  `C:\sc-worker\exp81\games\<game dir name>`.
  - Checked against a server-side sha256 list of the same files, like 008c's byte check
    (2026-12-06, 359 of 359).
  - propose's own `video_identity` check and strict frame counts then apply as written.
- **Weights:** `yolox_tiny.pth` is fetched once to `C:\sc-worker\exp81\yolox_tiny.pth` and checked
  against `9de513de…` (train-yolox checks it again via `--expect-init-sha`).
- **Results go back to the server for step 5,** to `$Y` (the run dir with `train_log.json` and
  `best.pth`; the dump `.jsonl` with its producer record). Each is copied as `.tmp`,
  sha256-checked against the laptop's file, then renamed.

**Clean-up.** After each dump, its held-out game's video (Spencerport, Niagara Falls, Chili Vortex)
and that dump's local working files are deleted from the laptop, whether the dump succeeded or
failed, as chili4070.ps1 does. A retry copies them again. The tiles (training games only) stay
until the experiment ends.

**Paths.** In steps 3, 4 and 6 on the laptop:
- `$py` is `C:\sc-worker\venvs\<sha8>\Scripts\python.exe`;
- `$C` is `C:\sc-worker\exp81` (it holds `tiles_link_verdicts`);
- `$Y` is `C:\sc-worker\exp81\yolox`;
- `--game-dir` is `C:\sc-worker\exp81\games\<game dir name>`.

Every other flag is unchanged. Steps 0, 1, 2 and 5 keep the server paths.

**Runner.** Each step runs as a job in the laptop's GPU queue (`training/docs/FLEET.md`),
one at a time.
- The job records the GPU name, driver, CUDA and the venv freeze's sha256, and asserts fan mode 3
  at its start and end (a mismatch fails the step).
- The runner stops a job when available memory stays under 1 GB ; such a step is failed,
  never resumed.
- A failed or killed step is re-run from scratch, per this section's guards.

**Times on the 4070 (estimates, to be replaced by what the run logs).**
- **Training** (40 epochs, batch 16, input 640; the image count is step 2's): not yet measured on the 4070. The 1060 estimate was 2-3 h, and the 4070 will be faster. A training-step timing in this venv (batch 16, 640; fp32 with TF32 off, fp32 with TF32 on, bf16; synthetic data, so a GPU-side lower bound) runs right after the current gate job. Its numbers are sent as a follow-up and go in here.
  - The first epoch's minutes are logged.
  - The 240-minute cap holds.
- **Spencerport dump** (17,450 active-play frames at stride 4, 60 tiles each): at most about 3.5 h. That bound is B's measured rate on this GPU (0.90 s per frame at 75 tiles, BU15, 2026-12-06), scaled to 60 tiles and 17,450 frames. YOLOX-Tiny is much lighter than B, so the dump is expected to be bound by video decode rather than by the GPU. propose's progress log gives the real rate.

**Device for comparisons.** K1 compares YOLOX's candidates (this GPU, fp32, TF32 off) with
B's gate-chain candidates on the same Spencerport frames. Those were made on the GTX 1060 (a
Pascal card, so fp32), and the in-frame step scores B's tiles from the same files. Both sides
are fp32, but on two GPUs. Their rounding differences have not been measured for these two
models, and this is disclosed rather than corrected. B's files are the gate's own: re-making
them on the 4070 would change what is being compared.

**Where and how much.**
- Everything runs on the GPU server (`DESKTOP-5L867J8`, GTX 1060 6 GB), in
  `G:\pipeline_work\test\yolox\venv`, and only after B's gate verdict frees the GPU (about
  12:30 on 12-08). Nothing enters the gate queue before that, and nothing runs before the review's
  GO.
- GPU-hours, all estimates measured in the run:

  | step | GPU-h |
  |---|---|
  | training | 2-3, hard cap 4 |
  | Spencerport candidate dump | 3-4 |
  | Niagara and Chili Vortex dumps, only if Spencerport passes the adopt rule | 6-8 |

  So 5-7 GPU-h to the Spencerport decision. The replays run on CPU.

**Arms (CPU replay, `tile_policy_sim`, whole Spencerport, Mark's labels).**
1. **Proposal only (the candidate product).** YOLOX's top-P detections choose B's tiles (within
   3 m), plus the tracked windows. YOLOX's own candidates never reach the tracker or the selector
   (`--lr-propose-only`), so B_selB stays valid.
   - Cost: YOLOX's pass is 60 tiles x 17.2 / 64 = 16 B-tile units on the Iris Xe (`--lr-cost 16`).
   - Modes `replace_sweeps` and `every_frame`; P {1, 3, 6}; conf {0.1, 0.25}; full sweep every
     {10 s, never}; on the 10-setting tracked shortlist.
2. **YOLOX alone.** Diagnostic only: tracker R and the candidate ceiling, by band. No in-frame
   score, because no selector exists for its candidates.

**Instruments (all by band):**
- in frame with B_selB (the decision);
- the proposal hit rate, R5 and R15;
- the candidate ceiling (`--recall-by-size`);
- hours per game on the Iris Xe, the GTX 1060, the X Elite and the 8 Gen 3. YOLOX's own NPU time is
  not measured; Qualcomm's published profile is cited as a pointer only.

**Decision rules, frozen before any run (amended 2026-12-06 on the review's finding 7).** Every
comparison uses integer counts and their denominators from the replay rows (`h_*`, `n_*`,
`*_h*`, `*_track_n`, `prop_h_*`, `prop_n_*`), never a rounded share. A band whose denominator
is 0 stops the decision; it is not skipped.
- **Tracker R counts an untracked truth frame as a miss** (changed 2026-12-06). Before, a truth
  frame with no track estimate was dropped from that arm's denominator, so two arms could be
  scored on different label sets. Every arm is now scored on the same labels. Earlier window
  figures used the old rule and are not comparable number for number.
- **The tracked shortlist.** `tracker_qualifying`: the full-frame row, and the tracked settings
  whose tracker R10 and R15, on all GT and on far GT, are each at most 3 points below full
  frame's (inclusive: 100 h n_ref >= (100 h_ref - 3 n_ref) n). Ordered by unrounded
  `iris_s_raw`, ties by `tiles_raw`, then by the setting written as sorted JSON. The 10 cheapest
  are the proposal grid's base (`--policies-n 10`). The in-frame step takes the 40 cheapest B-only
  settings and, separately, the 40 cheapest proposal settings (`--inframe-n 40` each; amended
  2026-12-06, review round 2: one shared list could hold proposal settings only and leave K3 with
  no B-only comparator).
- **K1 (strict):** stop if YOLOX's far-band candidate ceiling R5 (`h_ceil_R5 / n`, source
  `yolox`, band far) is more than 10 points below B's 560 tiles' (source `B`) on the same labels:
  100 h_Y n_B < (100 h_B - 10 n_B) n_Y.
- **K2 (inclusive):** stop unless some proposal setting's far-band hit rate reaches 0.80:
  100 prop_h_far >= 80 prop_n_far.
- **K3 (strict):** the reference is the cheapest B-only tracked setting (lowest unrounded
  `iris_s_raw`, same tie-break) whose in-frame share with B_selB is within 2 points of full
  frame's (inclusive), overall and in each band. Stop if no proposal-only setting has a strictly
  lower `iris_s_raw`. If no B-only setting holds the in-frame share, there is no reference and
  the experiment stops at K3 (defined 2026-12-06, review round 3).
- **Adopt:** the cheapest proposal-only setting whose in-frame share with B_selB is at most 2
  points below full frame's, overall and in each of the near, mid and far bands (inclusive:
  100 h n_ref >= (100 h_ref - 2 n_ref) n), and whose `iris_s_raw` is strictly lower than K3's
  reference. Ties as above.
- **Confirmation on Niagara Falls and Chili Vortex.** The adopted setting is frozen. On each
  game, its in-frame share must be at most 2 points below that game's full frame, overall and in
  each band, on that game's own truth. One failure on either game is a failure; there is no
  re-tuning and no second candidate.
- **Kill (any one stops it, no further GPU):** K1, K2 or K3 as above.

**Review.** Under Mark's rule, the plan, the training code and the replay change go to the
independent review for go/no-go before any GPU time.

**Disclosure: runs made before the review (they broke that rule; recorded so the reviewer sees
them).** These were discarded CPU smoke tests, not part of the experiment; the experiment's own
runs are the server steps above, none of which has run. On 2026-12-05 the trainer was
smoke-tested on this PC's CPU:
- 12 epochs on synthetic tiles;
- about 15 minutes and then 3 epochs on 144 real tiles copied from `tiles_link` (stopped by the
  Orchestrator);
- a 6-step probe.

None used the server GPU or produced anything kept: every checkpoint and the copied tiles were
deleted. What they showed is already folded into the code above:
- A warm-up of one short epoch diverged; it is now quadratic over at least 1,000 steps, with the
  divergence stop.
- The input format was confirmed.
- The `yolox.data` module is avoided, because it pulls in the evaluators.

## EXP-BALL-80: selector context from the track, the viewport objective and nearby players (pre-declared 2026-12-05 ~19:22, before any run)

**Guiding principle (Mark, 2026-12-05; recorded at 20:02 before any result):** "in the end, I really
don't care exactly where the ball is, as long as it is within the frame that we render." The
in-frame share decides every step here. R15, exact-pick and rank figures are diagnostics only.
(DECISIONS 2026-12-05 (d).)

**ON HOLD (2026-12-05 19:23, Mark via the Orchestrator), before any run or result.** The ideas
are being reviewed first: is this the right direction, and what is the most efficient experiment?
Only Step 0's CPU classification runs. Nothing else below runs until the review reports. Its
changes come as dated amendments, before any result.

**Amendment 1 (2026-12-05 ~19:54, before any result; Orchestrator, adopting the design review).
This replaces the plan below. The original stays for the record but no longer applies.**
- **Step 0 (CPU, 12-06, after `b_arm_choose`).** A miss table of B_selB's misses on B's two
  EXP-BALL-79 folds (selection / detector / planning, as defined below). The track-context arms
  run only if the track context is within 8 m of the labelled ball on at least 9 labels.
- **Step 1 (CPU, 12-07).**
  - First, a noise floor: the selector recipe trained with 5 seeds.
  - Then (b1): soft targets over candidates within 8 m.
  - The window-knockout arm is no longer here: it is covered by EXP-BALL-79 amendment 2.
  - At most one arm survives, and it must beat B_selB by more than 2 noise SDs.
- **Step 2 (the decision).** 400 time-uniform truth labels that Mark adds on the two fit games,
  after his gate labels. The surviving arm is adopted only with at least +0.03 in-frame and an
  exact paired p < .05. It is for the next model only.
- **Step 3 (gated on step 2).**
  - Players, through a leave-one-game-out re-rank test first.
  - A CPU refit of the chain's weights.
  - B bursts on the training games only if those earn them.
- **No GPU before step 3.** The person-box export from 008b's decode is not done, and 008b is
  unchanged.
- The adopt rule above (> +0.03 pooled on the folds) is replaced by step 2's rule. The provenance
  clause stands: human labels are the only targets.
- The review's exact procedures (noise-floor SD, the test, the truth-label sampling and the re-rank
  test) are added as a further dated amendment, before step 1 runs.

**Amendment 2 (2026-12-05 ~19:55, before any result): the review's exact procedures.** Items
marked *(review addition)* pin down points amendment 1 left open.

*Common terms.*
- **Fit games:** Fairport 05.30 and BU15 06.07, each scored with selectors trained without it
  (EXP-BALL-79's folds). No gate game is read at any step.
- **Base:** B's gate selector recipe, as EXP-BALL-79 amendment 2 picks it, at seed 0.
- **In frame:** EXP-BALL-79's path. **Screen labels:** the ~284 human ball labels in the fit games'
  active play.
- **Distances** are world metres. A label's detected frame is the dumped frame nearest the label,
  at most 4 source frames away.
- Every target is a human label. Candidates, the chain's own track and person boxes are inputs
  only.

*Step 0 (CPU, ~15 min, once `b_arm_choose` has written the folds).*
- **Precondition:** the replay reproduces `b_arm`'s B_selB in-frame k/n on both fit games exactly,
  or it stops.
- **Miss table, per label.** Reported per game, pooled, and by band (near / mid / far thirds of
  the polygon's height):
  - hit: the label is in frame;
  - detector: out of frame, and no candidate within 8 m at its detected frame;
  - planning: out of frame, a candidate within 8 m, and the `ball_select` trajectory point at the
    label's frame within 8 m;
  - selection: out of frame, a candidate within 8 m, and the trajectory point more than 8 m away
    or absent.
- **Picks** are the Viterbi's output (`rerank`, before the aerial bridge and the Kalman smoother).
- **Bidirectional context at frame j:** linear interpolation, in metres, between the nearest picks
  before and after j, leaving out j's own pick. It is defined only when those two picks are at most
  64 source frames apart.
- **Causal context at frame j:** the last pick before j, moved at the constant velocity of the two
  picks before j when they are at most 16 frames apart (otherwise held still). It is defined only
  when that last pick is at most 32 frames before j.
- **Gates:**
  - N_track = selection misses whose bidirectional or causal context is within 8 m. a1/a2 are
    eligible only if N_track is at least 3% of scored labels (9 of 284).
  - N_virtual = detector misses whose bidirectional context is within 8 m. b2 is eligible only if
    it is at least 3%.
- **Also reported, no threshold:**
  - the true candidate's selector rank on selection misses;
  - how long a wrong track stays within 8 m of itself;
  - the share of human ball labels in 008b's dumps whose nearest candidate is 2-8 m away;
  - how often the fold selector's top pick changes between window features from the
    labelled-frame dump and from the dense dump.

*Step 1 (CPU, from 008b's labelled-frame dumps).*
- **Noise floor:** the base recipe at `kill_test_selector --seed` 0-4 in each fold. The seed sets
  the initialisation and the train/validation split, and nothing else. Statistic: pooled in-frame
  share over both folds on the screen labels, one number per seed. SD = the sample SD (n - 1) of
  the five.
- **Arms, five seeds each:**
  - W, the other window setting from the base. For information; it goes on to step 2 only if it
    is also the winner.
  - V (b1): the base recipe with soft targets. On a human ball frame, every candidate within 8 m is
    a positive with weight ∝ exp(−d²/(2·4²)), normalised to 1; the none target is 0. A frame is
    supervised when any candidate is within 8 m. Not-visible frames stay "none". Cross-entropy
    against that distribution, gold weight 20.
- **Screen:** delta = an arm's five-seed mean minus the base's. An arm survives if delta is more
  than 2 x SD. At most one goes on: the largest delta, or within 0.01, the one with fewer inputs.
  *(Review addition)* step 2 compares the survivor's seed 0 against the base's seed 0.

*Step 2 (the decision).*
- **Truth sets:** `render_gate truth-set --n 200 --seed 0` on each fit game, over `b_arm`'s active
  play (human-set halves, 15 s kickoff guard). That is 400 frames in the far-ball labeller, full
  frame, no hint: ball / not visible / out of play. Only ball frames are scored. About 25-30 min,
  after the 600 gate labels.
- **Paired test, pooled:** b = frames where the survivor is in frame and the base is not; c = the
  reverse; n = scored frames. Delta = (b − c)/n, and p = the exact two-sided sign test of b against
  c. Adopt (next model only) if delta is at least +0.03 and p < .05. Per-game rows are reported.
- **Top-up**, only if delta is +0.01 to +0.05 and p is at least .05:
  - *(review addition)* a frame is divergent when the two planned view centres differ by more than
    600 px horizontally or 300 px vertically;
  - 150 frames are drawn (seed 0) from the divergent active-play frames not already labelled, and
    labelled the same way (~10 min);
  - estimate = D·(b−c)/n over the labelled divergent frames + (1−D)·(b−c)/n over the truth sets'
    non-divergent frames, where D is the divergent share of active play;
  - adopt if the estimate is at least +0.03 and the sign test on the divergent frames has p < .05.

*Step 3 (gated; every adoption goes through step 2's rule).*
- **Window features fed as in use.**
  - *(Review addition)* runs only if the with-window recipe beats the knockout by more than 2 x SD:
    either in step 1 on B's folds, or on the existing dense candidate dumps of the earlier detector
    (`G:\ballresearch\selector\fullgame`, stride 8, 12 training + 2 fit games; human-only labels,
    five seeds, CPU).
  - The run: `propose --frames gtburst --burst 5 --burst-step 4` on the 12 training games, i.e.
    the label and 4 and 8 frames either side. About 10 GPU-h, after `040`.
- **Players (c).**
  - Person boxes: the shipped person model on the frame at 1/3 scale, cut into two 1280-wide
    tiles, each letterboxed to 1280, confidence 0.30, person class. A box counts when its foot
    point is inside the field polygon or within 60 source px of it.
  - Test frames: the fit games' ball labels in active play that have a B candidate within 8 m. The
    positive is the nearest candidate.
  - Features: the four in the original plan (centroid distance 50 m when there are no players).
  - The test: a within-frame softmax regression on the selector's log P alone, against the same
    plus the four features. Fit on one fit game, test on the other, both ways. Statistic: the
    share of test frames whose top candidate is within 8 m.
  - (c) runs only if that share rises by at least 5 points on both games, and only if it meets the
    cost rule (at most 0.25 h per game on the Iris Xe).
- **Chain weights.**
  - Grid: `select_emission_weight` {0.5, 1, 2} x `select_pnone_scale` {0.5, 1, 2}.
  - Cross-fit: the best cell on one fit game is applied to the other, both ways, and the two
    applied scores are pooled.
  - It survives at more than 2 x SD above the default cell.
- **a1, a2, b2:** as in the original plan, only if step 0's gates pass on B. They alone need the
  9-frame bursts.

**Amendment 3 (2026-12-05 ~20:02, before any result; Orchestrator, from Mark's principle).**
- **Step 0 adds a headroom check: framing that knows when it is unsure.** It is CPU only, on the
  base's fold chains.
  - For each selection miss, take the selector's top-k candidates at the label's detected frame
    (k = 2 and k = 3).
  - The test view: centred on the middle of those candidates' horizontal and vertical extent,
    with the smallest horizontal field of view that holds all k with 5% margin each side. The cap
    is the planner's widest view, 58° (`zoom_max_deg`, `missing_hfov_deg`). If the k candidates do
    not fit inside 58°, the label is not recovered.
  - The miss is recovered if the labelled ball projects inside that view (the render's own maps,
    as `in_view`).
  - The trigger is selector uncertainty: P(top-1) < τ, for τ in {0.3, 0.5, 0.7, 1.0}.
  - Reported for each k and τ:
    - selection misses recovered;
    - cost: the share of hit labels where the trigger fires, so the view would widen although
      top-1 was already right;
    - the median field of view of the widened views.
  - **Gate:** if any (k, τ) recovers at least 9 labels (3% of 284), a gated step-3 arm follows:
    "frame the plausible candidates when the selector is uncertain". It would be a planner change,
    measured by in-frame share through step 2's rule, like every other arm. The (k, τ) it uses is
    the one with the most recoveries among those that widen on at most 20% of hits. That cap is
    fixed now, because widening costs picture quality that the in-frame share does not see. (The
    Orchestrator confirmed the cap at ~20:05.) The chosen (k, τ)'s median widened field of view
    is reported with the result, so Mark's side-by-side render check can judge the zoom-out.

**Amendment 4 (2026-12-06 ~23:45, revised r3 ~00:30 12-07, before any result; EXP-BALL-82's
review, Orchestrator ruling): the top-up estimate is stratified by game and divergence, and each
cell is weighted by its active-frame count.**

Step 2's top-up estimate above has two errors:
- **Scorable share.** It weights each stratum's gain among scored frames by the stratum's share of
  active play. When strata differ in their share of scorable (ball) frames, that misstates the
  gain over scored frames.
- **Game length.** The initial draw takes 200 frames per game, whatever the game's length, so a
  short game's frames are more likely to be drawn. Pooling a stratum across games then
  over-weights short games.

**Replacement.**
- **Cells.** Each cell c is one game × one stratum (divergent, non-divergent).
- **Equal inclusion within a cell.** Within a cell every active-play frame has the same chance of
  being labelled:
  - the initial draw is uniform within the game;
  - the top-up is uniform over the pooled divergent frames not yet labelled.
- **Terms, for each cell c:**
  - A_c = the cell's active-play frame count;
  - m_c = the frames labelled in c, from both draws (ball, not visible or out of play);
  - n_c = the scored frames among them;
  - b_c and c_c are as in step 2, counted in c.
- **Estimate:**

  estimate = [Σ_c A_c·(b_c − c_c)/m_c] / [Σ_c A_c·n_c/m_c]

  So the hit differences and the scored denominators are weighted separately, cell by cell, by
  the cell's frames.
- **Empty cells.** A cell with A_c > 0 but no labelled frame (m_c = 0) stops the computation with
  a non-zero exit. It is not dropped.
- **Adopt condition, unchanged:** estimate ≥ +0.03 and the sign test on the divergent frames at
  p < .05.

**Checks.** The implementation must reproduce both of these exactly before it scores anything.
- **Check 1, scorable share (one game).**
  - Setup: divergent frames are half of active play, but only 10% of them are scorable, and every
    non-divergent frame is. Gains among scored frames are +20 points (divergent) and −2
    (non-divergent).
  - Old estimate: +9. True gain over scored frames: 0.
  - With A = 0.5 and 0.5, m = 100 per cell: n = 10 and 100, b − c = +2 and −2.
  - Estimate = (0.5·2/100 − 0.5·2/100) / (0.5·10/100 + 0.5·100/100) = **0**.
- **Check 2, game length (the review's example).**
  - Setup: game L has 2N active frames and game S has N. Half of each is divergent, and every
    frame is scorable. Divergent gains are −8 points in L and +28 in S, with no net change
    elsewhere. The true pooled gain is (N·(−0.08) + (N/2)·0.28) / 3N = **+2.0 points**.
  - Sample:
    - the initial draw has 100 divergent and 100 non-divergent frames per game;
    - net wins are −8 (L) and +28 (S);
    - the top-up adds 100 divergent frames from L (−8) and 50 from S (+14).
  - Cells:
    - L divergent: A = N, m = 200, b − c = −16;
    - S divergent: A = N/2, m = 150, b − c = +42;
    - each non-divergent cell: m = 100, b − c = 0.
  - Estimate = (N·(−16/200) + (N/2)·(42/150)) / 3N = 0.06N / 3N = **+2.0 points**. This is
    below the +3 adopt bar.
  - The pooled-stratum form gave +3.7 (0.5 × 26/350). That clears the +3 gain bar, although the
    sign test can still stop an adoption (for example, 188 wins against 162 losses fit these net
    counts at one-sided p ≈ 0.09).

*Why (the review's measurement, read-only, on the only dense chain the fit games have today: the
current detector + v7).*
- Of 284 labels, 182 were in frame. The misses were selection 71, detector 30, planning 1.
- N_track was 2 (0 of 64 bidirectional, 2 of 62 causal), and N_virtual 0 of 29.
- 56 labels have their nearest candidate 2-8 m away.
- The screen labels all come from hard-frame sets, which is why they screen and the truth sets
  decide.

**Why (Mark).** "Would it be better to train the selector to return the frame that it thinks
contains the ball instead of the selected ball? It could take the previous frame's location and
guess at ball position as inputs." And: "Could take player positions too, if we detect them, and
use them as a cluster around the ball."

Today the selector (`video_grouper/inference/ball_selector.py`) scores each candidate from local
features only: score ranks, geometry, persistence, and the nearest-candidate distances at t±1 and
t±2. The track comes afterwards, from the Viterbi + Kalman in `ball_select`. The selector design
note records why it has no track-history features: exposure bias. In training the history would
be clean, while in use it is the chain's own imperfect track. This experiment tests that idea
again with the bias designed out.

**This never changes the release gate.** The gate's arms, models and schedule are untouched. GPU
work runs only after `040`, the last gate item. An arm that wins goes to the NEXT model only.

**Provenance (for signing).** Every training target is a human label, held out exactly as in
EXP-BALL-78. B's candidates, the chain's own first-pass track and the person detector's boxes are
inputs only, never targets. The person model is the public COCO-pretrained person detector that
`phase_detect` already ships.

**Step 0 (CPU, decides which arms run).** It runs on EXP-BALL-79's held-out folds, once
`b_arm_choose` has written them (evening of 12-06). Each B_selB fold miss in the in-frame result is
put into one of three classes:
- **selection:** B had a candidate within 8 m of the labelled ball, and the pick was more than
  8 m away;
- **detector:** B had no candidate within 8 m;
- **planning:** the pick was within 8 m, but the ball was still out of frame.

An arm can only fix the misses its class covers. Arms (a), (b1) and (c) are run only if selection
misses are at least 3% of the scored labels. Arm (b2) is run only if detector misses are.
Otherwise none of them can clear the adopt rule's +0.03.

**Data.**
- **Held out:** the same two folds as EXP-BALL-79 (Fairport 05.30, BU15 06.07). Each fold uses B's
  dense stride-8 active-play dump from 008c. The baseline is that fold's B_selB
  (`b_arm/selB_fold_<game>.npz`), trained without the held-out game.
- **Training:** B's candidates in bursts on the 12 training games (`clean_label_proposals propose
  --frames gtburst --burst 9 --burst-step 4`, i.e. ±16 frames around human-labelled frames). The
  dense context features need neighbouring frames, which the labelled-frame-only dumps (008b) lack.
  The estimated cost is up to about 20 GPU-h at 2.87 s per frame. If the plan comes to more than
  20 GPU-h, the bursts are cut to 5 frames (±8). Every human label (ball or not visible) inside a
  burst is supervised.
- **Person boxes (arm c):** the shipped person model on every 10th frame (about 2 Hz) of the same
  bursts and held-out dumps. Each candidate uses the nearest sampled frame, with no interpolation.
  A 1 Hz variant is read by thinning the same dump.
- **Context window.** All track context is computed inside ±16 frames, on training bursts and on
  held-out games alike, so the train and held-out context have the same length.

**Arms (all trained with `kill_test_selector`, v7's recipe, human labels only).**
- **(a1) causal track.** Pass 1 = the base selector and `ball_select`'s Viterbi + Kalman. The
  forward Kalman one-step prediction at t comes from pass-1 picks before t. New features per
  candidate:
  - distance to that prediction, in metres per frame, log-scaled like `cont_*`;
  - the cosine between the candidate's offset and the predicted velocity;
  - frames since the last pass-1 pick.
  Pass 2 is the new selector.
  - *Feedback trap:* on training games, pass 1 uses a selector cross-fitted without that game
    (leave-one-game-out inside the fold). On held-out games it uses the fold's base selector.
    Context never comes from labels.
- **(a2) bidirectional track.** As (a1), but the context is pass 1's smoothed position at t,
  interpolated from the nearest pass-1 picks before and after t. Frame t's own pick is left out.
- **(b1) viewport objective.** Base features, but the training target counts every candidate
  within 8 m of the human ball as the ball, rather than only the one within 2 m (`--snap-m`).
  Mass is spread over them by exp(−d²/2·(4 m)²). It rewards picks that keep the view on the ball.
- **(b2) virtual candidate.** On top of the better of (a1) and (a2): one extra candidate per
  frame at pass 1's bidirectional position, flagged `is_virtual`. It is the target only when no
  real candidate is within 2 m and it is within 8 m. This lets the chain follow the ball through
  a detector miss.
- **(c) player context.** Base features plus person features from the boxes:
  - players within 8 m (count / 10);
  - log distance to the centroid of the players within 15 m (the cluster);
  - log distance to the nearest foot point;
  - `on_person`: the candidate lies inside a box, above its bottom 15%. These are the head and
    limb distractors of EXP-BALL-47.
- **(a+c)** the better of (a1) and (a2), together with (c).

New features are appended to `FEATURE_NAMES` (append-only, so shipped selectors still load).
They are computed inside `ball_select` behind a config switch. The in-frame measure therefore
runs through the product step itself.

**Measures.**
- **Primary:** in-frame share through `ball_select` + `plan_camera` + the render view on the two
  held-out folds, pooled (about 284 human labels). This is EXP-BALL-79's path (`tile_policy_sim
  --inframe-policies`).
- **Secondary:** `kill_test_selector`'s held-out top-1 R15, split near / mid / far.
- **Cost (c):** the person model's ms per sampled frame on the GTX 1060 (CUDA and DirectML) and
  on the Iris Xe laptop, if it is available. Added hours per game are reported at 2 Hz and 1 Hz.
  (c) is adoptable only if it adds at most 0.25 h per game on the Iris Xe at its cadence, so it
  cannot undo the speed work (EXP-BALL-75, EXP-DEV-4/5).

**Adopt rule (fixed now).** An arm replaces B_selB for the next model only if its pooled held-out
in-frame share beats B_selB's by more than 0.03. If several arms clear it, the highest wins; within
0.01 of each other, the one with fewer new inputs wins. Per-fold rows are reported. It never
changes this gate.

**Schedule.**
- Step 0: CPU, evening of 12-06.
- Feature code: CPU, 12-06 to 12-07.
- GPU bursts and person dumps: after `040`, about 12-10 (about 20 GPU-h plus the person pass).
- Results: about 12-11.

**Result:** pending.

---

## EXP-BALL-79: B's gate arm, chosen on training games: score calibration or B's own selector (pre-declared 2026-12-05 ~13:00)

**Why. B with selector v7 on B's raw scores is not a valid gate arm.** On the dense SPC window
(g 3397-9382, every 8th frame), the product's `ball_select` (v7) + `plan_camera` + the render
step's per-frame view were scored on 133 human labels in active play (`tile_policy_sim
--inframe-policies`). The current model's (hn4) candidates give .918 in frame. B's raw candidates
give .135, and the trajectory sits at x 6351-7649 while the labelled ball spans x 2357-7274.
B's scores multiplied by 1.8 give .850. (Found by the tracked-tiles work; .1353 and .8496
reproduced independently from B's chain-2 grid dump.) v7 was fitted to heatmap-scale scores. On
that window the per-frame top-1 medians are:

| model | top-1 median | p25-p75 |
|---|---|---|
| hn4 | .854 | .83-.89 |
| C | .734 | .65-.79 |
| B | .467 | .39-.52 |
| D | .451 | .36-.62 |

So every box model is off v7's scale. B's gate detections (`gate/chain/B`) are unaffected and
are reused. Only `ball_select` + `plan_camera` re-run, on CPU. The B (raw + v7) gate rows will be
scored and reported, but as this known-invalid arm, not as B's verdict.

**Arms (both re-select B's saved gate detections, on CPU):**
- **B_cal + v7.** Every candidate's score goes through a monotone map onto hn4's scale. The map
  is quantile matching of B's per-frame top-1 score to hn4's on the same frames (nearest hn4
  frame, at most 2 apart): 21 quantiles, with (0, 0) and (1, 1) ends, piecewise linear. It is
  stored as `{"breakpoints": [[raw, cal], ...]}`, `gate/B_cal/score_map.json`.
- **B_selB.** B's raw scores with EXP-BALL-78's selector: trained only on human labels, on B's
  candidates on the 12 training games' labelled frames.

**Fit games.** Fairport 05.30 and BU15 06.07. They are the only training games with both a dense
hn4 dump (`cand_hn4`, stride 4, the calibration reference) and enough human labels: 141 and 143
in active play. WNY Flash 05.30 also has a dense hn4 dump but only 34 labels, so it is not used.
B runs on their human-set active play (15 s kickoff guard) at stride 8: 8,515 + 10,262 frames,
about 10 GPU-hours. In-frame needs dense candidates, for the same reason as the chain 2
correction. The labels are about one per 400 frames, so short windows hold too few.

**Choice rule (frozen now, before any B gate-game score exists).** Two folds, each leaving one
fit game out:
1. Fit the calibration on the other fit game, and train B_selB on the 11 other training games.
2. Score both arms' in-frame share on the held-out game through the product chain
   (`tile_policy_sim --inframe-policies`: `ball_select` + `plan_camera` + the render step's view,
   human labels in active play).
3. Pool over both folds (about 284 labels), with a Wilson 95% interval for each arm.
4. **B's gate arm is B_selB only if its pooled in-frame beats B_cal's by more than 0.03. Within
   ±0.03 the tie rule picks B_cal** (the simpler change: v7 unchanged, one monotone map).

The same runs also report hn4 + v7 and B raw + v7 on the same frames. hn4 + v7 is the regression
check on this dense path, computed before any GPU was spent: Fairport 05.30, 109 of 141 = .773,
and BU15 06.07, 73 of 143 = .511 (pooled 182 of 284 = .641). BU15 is well below hn4's .918 on
the SPC window and below Fairport. It is a game noted before as truncated with a no-play plateau.
It was then diagnosed on CPU, before 008c (2026-12-05 ~13:30). **It is genuine hn4 + v7 behaviour,
not a path or label artifact, so BU15 stays unchanged.**
- **Labels.** Labels and frames line up: 6 of 12 rendered missed frames were checked by eye, and
  the ball sits under the label at the labelled frame (e.g. g 373, at a player's foot; g 54473,
  at #5's feet on the near touchline). The field outline matches the touchlines, and the active
  play is the human-set halves.
- **Misses.** By band, near 1 of 19 in frame, mid 32 of 53, far 37 of 67, above the far line 3
  of 4 (Fairport: near 25 of 35). By half, 32 of 61 and 41 of 82. All 70 misses are 100 px or
  more from the chosen trajectory point. In 25 of them hn4 had a candidate within 30 px of the
  ball, so the selector picked another candidate. In 45 it had none near the ball, so the
  detector missed it. hn4 has a candidate near 85 of 143 BU15 labels, against 111 of 141 on
  Fairport.
- **Rendered frames.** The selector holds a spurious far-touchline or midfield candidate while
  the ball is near the camera or by a goal, and the view stays high. Near balls fall below it.

Both arms are scored on the same frames and path, so the comparison stays like for like. After the choice, the gate's calibration is fitted on both fit games and the gate's B_selB is
trained on all 12 training games. The choice is written to `gate/b_arm/choice.json` with its
timestamp, before the B_cal and B_selB gate chains run. Both arms' gate rows are scored. The
frozen primary arm is B's gate verdict, and the other is reported alongside. Runner:
`gate/b_arm.py` (plan / detect / choose).

**Fallback models.** C and D get the same procedure, frozen here: quantile-matched calibration
fitted on their own candidates on the same fit games' active play. It runs only if the fallback
is needed.

**Amendment (2026-12-05 ~19:30, before any result of this experiment exists; Mark, via the
Orchestrator).** Mark 2026-12-05: the release model must be clean end to end for signing; v7 was
not trained on clean labels. **B's gate arm is therefore B_selB, whatever the comparison shows.**
The choice rule above no longer picks the arm. The folds still run, and their pooled rows and the
pick the original rule would have made go into `choice.json` (`original_rule_pick`), for
information only. B_cal's gate rows are scored for information only and cannot pass. `b_arm.py
choose` writes `"primary": "B_selB"`. Recorded in DECISIONS 2026-12-05.

**Amendment 2 (2026-12-05 ~19:53, before any result of this experiment exists; Orchestrator,
applying Mark's "I want something that will work"): the selector recipe.**
- **The problem.** The human-only selector recipe (EXP-BALL-73, EXP-BALL-78) trains on candidate
  dumps of labelled frames only. Its four window features (`cont_p1`, `cont_m1`, `cont_p2`,
  `cont_m2`) therefore measure the distance to the next labelled frame, not the next detected
  frame. In the 12 training games' dumps the median gap per game is 8-56 frames on the four
  densely labelled games, and 292-5,392 on the rest. About 37% of frames have a labelled
  neighbour within 8 frames, and none at 4, the product's stride. `ball_select` computes the same
  features over the dense detection grid. Found by a design review; gaps checked on the server.
- **The rule.** B_selB is built in two recipes:
  - the current one;
  - a window knockout: `kill_test_selector --knockouts window`, whose exported keep mask drops
    the four features at inference too.

  On each fold both are scored through the product path, next to the other arms.
  **The gate's B_selB uses the knockout, unless the current recipe beats it by more than 0.03
  pooled fold in-frame.** The knockout wins ties, because it is the same in training and in use by
  construction. `b_arm.py choose` builds both full selectors, copies the chosen one to
  `selB/selector_humanonly_B.npz`, and records `selB_recipe` in `choice.json`.
- **Arm A.** A has no candidates on the fit games, so it has no folds and gets the knockout.
  `selA/selector_humanonly_A.npz` was rebuilt as the knockout on the same dumps and labels at
  19:52 on 12-05. It drops exactly the four features, and the export parity is 2.4e-07. The
  previous file is kept as `selector_humanonly_A_current.npz`. A plumbing run through `ball_select`
  + `plan_camera` on a fit game completed.

**Amendment 3 (2026-12-05 22:19, before any fold result exists): train/serve parity and guarded
inputs. These are parity and integrity fixes, not tuning choices.**
- **Blob size.** The product's `ball_select` passes no blob size to the selector by default
  (`select_use_blob_size=False`): the selector's size feature reads "unknown" in use. The
  human-only selectors (EXP-BALL-73 A, EXP-BALL-78 B) were trained on dumps that carry real
  sizes. Both selectable arms are now trained with `kill_test_selector --size-unknown`, which
  drops sizes in training as the product does in use. Found by a code review. A_selA (the
  knockout, 19:52) is rebuilt the same way, on the same dumps and labels: `selB_run.py rebuild
  --arm A`.
- **Bound labels.** A selector label file records its dump's sha256 and its game. The game is
  proven by the dump's own `game_id` (new dumps) and by the dump's GT balls equalling the game's
  person-made ball labels (all 12 of A's existing dumps match exactly). Training refuses a stale,
  unbound or empty file, any game outside the 12-game allowlist, and any fold other than 11/1. All
  three gate games are refused everywhere. Person-made frames must be on the dump grid exactly
  (no snapping to a nearby frame). On A's 12 dumps, the guarded build gives the same label count
  per game as before.
- **Fold scoring.** It scores person-made labels only, on integer counts. The two B_selB recipes
  must score identical labelled rows, and the recipe rule is "more than 0.03" in exact integer
  arithmetic. An exact 0.03 tie went to the current recipe under the old float comparison; it
  now goes to the knockout, as the rule says.
- **Excluded labels.** The labels the provenance review excludes from training are also left out
  of the fold scoring truth, through the same exclusion list, with the counts logged. Labels that
  cannot be traced do not decide the recipe either.
- **Outputs.** `b_arm.py choose` stages everything under `b_arm/runs/<id>`. It validates the
  export with the product's loader and publishes the selector and score map atomically, then
  writes a completion record. Publication is one-shot. The gate items run `b_arm.py verify` before
  they read anything.

**Amendment 4 (2026-12-06 ~01:20, before any choose result exists): one fixed decoder and device;
B_cal and hn4_v7 dropped from this round.**
- **Why.** Hardware (NVDEC) and software decoding can differ in pixels, and CUDA and CPU
  inference differ in precision paths. Either can flip detections near the 0.05 floor, so arms
  are comparable only when made with the same decoder and device (review, 2026-12-06).
- **Fixed and recorded.** Every proposal dump the arms are compared on is made with the software
  decoder on cuda: `propose --no-hwaccel --device cuda --expect-weights-sha <B ckpt>` (B) and
  `eval_detector --ckpt --require-cuda --no-hwaccel` (A). The decoder and device are in each dump's
  production record, and a dump whose record differs is not reused. Each queue item checks its
  checkpoint's sha256.
- **hn4's whole-game dumps.** They were made with `dump_game_candidates`' defaults (NVDEC with a
  software fallback, cuda when available) and record neither the decoder nor the device. They
  feed only B_cal's score map and the hn4_v7 row, both information only (the pick is B_selB by
  the 2026-12-05 amendment). This round therefore drops B_cal and hn4_v7: `b_arm.py` reads no
  hn4 dump, fits and publishes no score map, and scores B_selB, its window knockout and B+v7.
  A later round re-dumps hn4 on the two fit games with the fixed decoder and device recorded;
  `hn4_frames` refuses any other dump.
- **B's gate chains.** The product's detection step decodes in software (PyAV), and each chain
  logged the CUDA provider in its own process. h1's 10,225 inferences took 8 h, a CUDA rate (CPU
  measured 8.7 s per frame). These chains stand.

**Amendment 5 (2026-12-06 ~02:50, before any choose result exists): every in-play person label
on the dump grid; `--device` held out of propose.**
- **Coverage.** The human-only label build requires every in-play ball frame and every in-play
  not-visible verdict on the dump's grid. Before, a not-visible verdict counted only inside the
  ball labels' span, and `eval_detector --gt-frames-only --also-novis` dumped only those. With an
  explicit span (the arms pass 0..1e9) it now dumps every verdict in that span. On the 12 games
  this adds 6 in-play verdicts the old dumps left out: Pittsford 05.07 2, Fairport 05.30 1,
  Irondequoit 1, Cleveland 2. The old dumps of those games are refused and rebuilt.
- **Device.** Amendment 4's `propose --device cuda` is not passed this round. rfdetr 1.12.1 moves
  the model to its device on the first predict, after propose's device check. B's dumps record
  the device propose observes. A's `--require-cuda` stands.
- **Frame counts.** Before 008b/008c, every segment of the 12 games must hold the frames game.json
  declares (dry run 2026-12-06: 209 of 209).

**Amendment 6 (2026-12-06 ~04:30, before any comparison runs): binding B's gate chains made
without a chain record ("evidence+resample"); the release truth rule.**
- **Why.** Queue item 010 runs B's gate chains with a `gate_run.py` that writes no
  `chain_inputs.json`, so all six B halves (Spencerport, Niagara, Chili) are unbound. No hash of
  their inputs was recorded when they were made, so they cannot be checked by comparing digests.
  B_selB, B_cal and B_heur start from these detections. The old silent "adopt" is removed: an
  unbound chain is exit 3 unless `bind-legacy` below binds it.
- **Snapshot.** The sha256 of `B.onnx`, the export's own copy, selector v7, every half clip and
  its record, every non-video file in `chain\B` and the three `game.json` files, taken read-only at
  2026-12-06 03:57 (`gate\bundles\legacy_B_inputs_20261206_035711.json`, sha256 7775543C...AB0D;
  gate repo e30c64a0). It is taken again when 010 ends. Any difference in an input refuses every
  half that used it.
- **Evidence (each required, per half).**
  - The chain log shows ok=True for ball_detect, ball_select and plan_camera.
  - `detections.json` names `gate\models\B.onnx` and has stride 4 and the clip's n_frames.
  - Every input file is older than the log's first line, and its size is unchanged.
  - `B.onnx` has the same sha256 as `models\B_export\rfdetr-small.onnx` (0207b0c1...).
- **Resample.**
  - **Frames.** 50 frames per half, drawn from that half's `detections.json` frame keys (sorted)
    with `numpy.random.default_rng(20261206).choice(keys, 50, replace=False)`, a new generator
    per half.
  - **Detector.** Re-detected on the server GPU, after 010 ends and before the gate checkout
    moves.
    - Same `B.onnx`, with `CUDAExecutionProvider` required.
    - Same decode: PyAV, sequential, `bgr24`.
    - Same detector code: `video_grouper/inference` and `steps/ball_detect.py` are byte-identical
      between e30c64a0 and the deploy commit (checked; refused otherwise).
    - Default `BallDetectStepConfig`, and the chain's own `field_polygon.json`.
- **Tolerance (stated before running).**
  - **Rule.** Same candidate count per frame. Rows are paired after sorting by score, then x.
    Each pair must agree to |dx|, |dy| <= 0.5 px (source pixels), |dsize| <= 0.5 px and
    |dscore| <= 1e-3.
  - **Why these values.** Same model, runtime and decode: only GPU kernel order differs, about
    1e-5 relative on logits. A wrong model, clip or frame moves candidates by tens of pixels or
    more.
  - **Boundary exception.** A count may differ by rows whose score lies within 1e-3 of the floor
    (`detect_confidence` 0.1) or of the top-k cut.
- **Refusal.** Any frame out of tolerance, any missing evidence or any snapshot change: that half
  is NOT bound and is re-run under the pinned code.
- **Record.** A bound half's `chain_inputs.json` carries `"bound_by": "evidence+resample"`, the
  evidence, the sampled frames, the maximum differences and the snapshot hashes. Scores over it
  show this.
- **Truth rule (render_gate).** DECISIONS 2026-12-04, as written: "200 frames per game drawn at
  random (fixed seed) from active play ... Not-visible and out-of-play frames are reported and not
  scored." A release score needs the 200-frame sample with a verdict on every frame (less frames the
  exclusion list removes). It scores in-frame over the frames with a ball point. The code had
  required 200 scorable rows, which a sample with any not-visible verdict can never reach.

**Amendment 6 correction (2026-12-06 ~05:00, before any resample has run).**
- **Floor and top-k.** The boundary exception's floor and top-k are the detector's own, not the
  step config's. B's box-query detector logs "floor=0.05 top_k=20" (`detr_detector.SCORE_FLOOR` /
  `TOP_K`; chain log 2026-12-05 11:42:52), so for B they are 0.05 and 20. The bound record
  stores them.
- **Chain start.** It is the `gate_run.log` line "RUN chain_<model>_<half>". The chain log's
  step lines carry no timestamp. `field_polygon.json` is written by the chain's first step from
  game.json, so it is exempt from the "older than the start" check. It must still match both
  snapshots.
- **Which halves.** 010 yielded at 04:04 after Spencerport, as pre-declared. Niagara and Chili
  run again as item 009. If the round-5 code is deployed before 009, only Spencerport's two
  halves are bound this way; otherwise all six are.

**Amendment 6, second correction (2026-12-06 ~08:00, before any resample has run; review round 6).**
These rules are stricter, not looser.
- **Snapshots are never merged.** Each chain input (detector, clip and its record, field polygon,
  game.json, v7) must be in every snapshot with the same bytes and size. Before, a file first
  seen in a later snapshot became its own baseline.
- **Outputs are checked too.** field_polygon.json (the chain writes it from game.json as its first
  step, so it is an output of the chain), detections.json, trajectory.json and camera_path.json must be in
  the latest snapshot, equal to every snapshot that holds them, equal now, and last written
  between the chain's "RUN" line and its "EXIT 0" line in `gate_run.log`. A half with no
  "EXIT 0" line is refused. The 03:57 snapshot predates h2's outputs, because h2 was still
  running, so they are checked against the later snapshot and the time window.
- **Frame keys.** The detections' frame map must hold at least 50 keys, each a canonical frame
  number inside the clip ("12", never "012" or "12.0"). The resample refuses any row with a
  value that is not a finite number.
- **Both halves by name.** Every game the model ran on must have h1 and h2, each either recorded
  by the chain or bound now. A half with no clip or no camera path is refused, never skipped.
  Any refusal is exit 3; other halves that pass are still bound.

**Amendment 6, third correction (2026-12-06 ~09:45, before any resample has run; review round 7).**
Stricter again.
- **Every gate game.** Each of the three gate games must have h1 and h2 for the model, whether
  or not a chain dir exists. A game the model never ran on is refused, not skipped.
- **Existing records are checked.** A half that already has chain_inputs.json must still match
  its inputs and outputs, or it is refused.
- **No change during the resample.** After the re-detection, every input and output is hashed
  again; any difference from the snapshot-checked digest refuses the half. The binding records
  the snapshot-checked digests, never a second read.
- **The detector is read once.** The resample builds its session from the ONNX bytes whose digest
  was checked against the snapshots, as the gate's chains now do (training/gate/pinned_chain.py).
- **Every row is finite.** Every detection row of the half, not only the 50 resampled, must be
  finite numbers.

**Amendment 7: the fold detection runs at the gate's density (2026-12-06 ~12:40, before 008c has
run, so before any fold detection, B_cal map or recipe comparison exists; decided by the
Orchestrator; review round 7).**
- **Why.** The gate chains detect every 4th frame (the product's `detect_frame_interval=4`). The
  pre-declared fold detection (008c, `b_arm.py detect`) ran at every 8th. That would have
  measured the arms, and made the with-window vs knockout recipe choice, on a different candidate
  density from the one the gate scores.
- **Change.** 008c's fold detection runs at stride 4 (`b_arm.STRIDE`). This covers
  `propose --stride`, the plan's frame grid, and the plan and detect records, which name the
  stride. Everything that follows from it runs on those stride-4 proposals: the B_cal map, the
  fold in-frame scores and the recipe choice.
  - The hn4 regression row reads hn4's own stride-4 dump with no subsampling.
  - Proposals recorded at stride 8 are refused (detect aborts) and never reused.
  - **Same frames, not just the same density (review round 7, 2026-12-06 ~15:00).** Stride 4
    alone still left a different phase and window: the fold grid started at the kickoff after a
    15 s trim (frames 151, 155, ...), while a gate chain detects clip frames 0, 4, 8, ... from the
    first frame of the segment holding the kickoff (152, 156, ...), and the gate truth has no
    trim. The fold detection now uses the gate's exact grid (`active_grid(gj, 4, 0.0,
    "segment")`: no kickoff trim, the gate clip's phase), the plan records it (`ko_guard_s`,
    `grid_anchor`, a digest of the grid), and fold in-frame scoring checks that B's proposals
    are exactly that grid (`--expect-grid 4 --grid-anchor segment --ko-guard-s 0`) and are the
    bytes hashed when it was launched.
  - **The whole clip, not only its in-play part (review round 8, 2026-12-06 ~14:40).** A gate
    chain detects every 4th frame of each half's clip, and the clip starts at the first frame
    of the segment holding the kickoff, so ball_select and plan_camera see frames before the
    kickoff (650 on Fairport h2 and 1,447 on BU15 h2, by the review's count). The folds now
    detect on exactly those frames (`active_grid(gj, 4, 0.0, "clip")`: every 4th frame of each
    half's clip, pre-kickoff and post-whistle included), so a track set up before the kickoff
    carries into the scored view as it does live. The fold still scores in-play labels only,
    and now every in-play label inside its clip, including those between the kickoff and the
    first candidate (`tile_policy_sim.in_play_labels`; before, a bound on the dump's first and
    last frame dropped them).
- **Unchanged.** The recipe rule (knockout unless the with-window recipe beats it by more than
  0.03 pooled fold in-frame, on integer counts over an identical frame set), the fit games and
  the folds. The 15 s kickoff guard is dropped from the fold frames (above), so they match the
  gate's own truth window.
- **What a rehearsal had already shown, and when.** Before this amendment was written, the gate steward ran the
  whole arm once end to end on a development machine to check the plumbing (05:38-07:23 on 12-06, at
  the old stride 8). Its data were real fit-game data, but very little of it: three 260-frame
  segments (780 frames) cut from the Cuyahoga Valley 03.21 home game, with that game's three
  human ball labels in play. Both "fit games" in the rehearsal were this same clip and the same
  three labels under two game IDs, so the two folds are one measurement twice. It logged
  (`b_arm.log`, 07:21-07:22, and its `choice.json`): every arm in frame 3/3 in each fold (B_selB,
  B_selB_window_ko, B_raw_v7), pooled 6/6 each, and the recipe `window_ko`, chosen because the
  with-window recipe was not ahead (a tie; the knockout wins ties). The steward saw these lines at the
  time, before writing this amendment (12:14). They carry no information about either recipe:
  three labels, all hit by every arm. The amendment does not depend on them in any case. Its
  rule is to measure on the frames the gate scores, which holds whichever way the result goes,
  and the recipe rule itself is unchanged.
- **Status: disclosed, not blind (Orchestrator, 2026-12-06).** This amendment was written after
  the rehearsal's fold results had been seen, so it is not a blind pre-registration. It is
  accepted as disclosed: the rehearsal had 3 labels, every arm tied, and it was uninformative.
- **Operational amendment, 2026-12-06: where the dense fit-game detection runs (a device
  change, not a method change).** The release score waits on the selector, and the selector
  waits on the dense detection on the two fit games. On the GPU server (a GTX 1060) that
  detection is estimated at about 22 h, after the B gate chains finish: Fairport 19,215 frames
  × 45 tiles and BU15 22,220 × 75, at the rate of this morning's two Spencerport tile runs. It
  now runs on a second machine's GPU (an RTX 3060 Ti), in its free weekday windows, alongside
  the gate chains.
  - **The method is unchanged.** It is the same propose command with the same arguments: the
    PyTorch checkpoint pinned by digest, 560-px tiles, overlap 64, the whole-clip stride-4
    grid, software decode, cuda. It runs on the same game.json bytes, so the same frames.
  - **One GPU for all of it.** Different GPU generations compute differently: Ampere runs
    cuDNN convolutions in TF32 by default and Pascal in fp32. So scores differ in their low
    bits, and a candidate at the 0.05 floor can appear on one and not the other. Every fold
    arm reads the same candidates, so the comparison is valid when ALL of the dense detection
    comes from one device. It is never mixed across machines.
  - **No TF32 (Review gate, 2026-12-06).** The folds pick the recipe that the gate then scores on
    the server's fp32 chain. So the second machine runs propose with `--no-tf32`: full fp32,
    as on the Pascal card. It undoes rfdetr's import-time `set_float32_matmul_precision("high")`
    and cuDNN's default TF32. detect passes the same flag (no effect on Pascal), and the import
    requires it (`DETECT_ARGS`). Results still differ across GPUs in rounding order, but not
    in precision.
  - **Windows.** Each window resumes the same run. propose resumes only a dump written by the
    same producer with the same arguments, and drops a frame cut off mid-write. Each frame's
    rows depend only on that frame's pixels (each segment decodes on its own, and batches are
    one frame's tiles), so the resumed run's rows are the rows of one uninterrupted run on that
    GPU. No chunk files and no merge.
  - **Import.** `b_arm.py import-detect <dir> <gpu name>` adopts the finished dumps only when
    each is a complete propose run with detect's arguments (`DETECT_ARGS`), on the server's
    game.json (`game_json_sha256`) and the server plan's grid (`frames_sha256`), from B's
    pinned checkpoint, on cuda, from the same recordings by content (each segment's
    `store_versions.video_identity` sha256, recorded by propose and compared with the server's).
    It then writes the same inputs and completion records detect
    writes, plus `B_<gid>.produced_on.json` naming the GPU. Then 008c's `detect` keeps them and
    `choose` runs as declared.
  - **Device change, 2026-12-06 ~21:45 (before any 008c output exists).** The whole dense
    detection runs on the laptop worker's RTX 4070 Laptop GPU instead of the RTX 3060 Ti. That
    worker runs it continuously rather than in weekday windows, and nothing made on the 3060 Ti
    is kept or mixed in.
    - **Measured there at 008c's exact arguments** (B's pinned checkpoint, `--no-tf32`,
      `--no-hwaccel`, 560-px tiles, overlap 64, batch 8, top-k 20), 400 frames each, in the
      laptop's Performance power mode (fan mode 3, both read at the start and the end of each run),
      driver 591.66: Fairport 0.57 s per frame at 45 tiles (another job's CPU load was running, so
      this is an upper bound) and BU15 0.90 s per frame at 75 tiles. Per tile, 12.7 and 12.0 ms
      agree. That is about 3.0 h + 5.6 h for the 19,215 + 22,220 frames above.
    - **The power mode does not change outputs.** A fixed 595-frame B.onnx detection on this GPU
      gave the same candidates, frame by frame, in Performance mode as in the earlier default-mode
      run, with TF32 on and off. (That is the ONNX chain detector; propose's own outputs across
      power modes were not compared.)
    - **Unchanged:** the propose command and arguments (`DETECT_ARGS`), `--no-tf32` (Ada would
      otherwise use TF32), the game.json bytes, the recordings by content, one GPU for all of
      it, resume by re-running, and the import naming the GPU
      (`b_arm.py import-detect <dir> "NVIDIA GeForce RTX 4070 Laptop GPU"`). The runner also
      refuses to start unless the power mode is Performance, and records the mode and driver.
- **Deploy amendment, 2026-12-06 ~20:20 (before 008b, the Chili halves or any import has run):
  the server's gate checkout is fa5a7405, not 73173e03.** fa5a7405 is 73173e03 plus the reviewed
  import of halves made on another GPU (`gate_run.py import-chain`, amendment 8 on that branch):
  3 files, additions only. `video_grouper`, `run_pipeline_chain.py` and `pinned_chain.py` are
  byte-identical to 73173e03 and to the checkout that made the existing halves (e30c64a0), so no
  chain and no 008b code changes. The checkout item keeps its chain-unchanged precondition, and
  the 008b item keeps its own sha check.
  - **What runs after the imports.** The held item that would resume B's chains on the server
    (the old root `gate_run.py B`) is the fallback only. It is released only if Chili is not
    imported, and then it runs the missing halves on the 1060. If both Chili halves are
    imported, it is retired unrun. With every half present it computes nothing, but it would
    still rewrite `gate_clip.json` (same bytes) in all six placed halves. The scoring then reads
    the imported halves, recorded by `chain_inputs.json` (`bound_by: "import"`), through the
    deploy snapshot and 008f as declared.
- **Known mismatches that remain, disclosed rather than corrected:**
  - **Window features are trained on sparse gaps.** B_selB's selector is trained on B's
    candidates at the human-labelled frames of the 12 training games (008b,
    `propose --frames gt`). Their spacing, measured on the server 2026-12-06 (3022 frames): gap
    p10/50/90 = 8/56/712 frames. 3% are within 4 frames, 37% within 8 (nearly all exactly 8),
    44% are over 100. The window features (cont_p1/m1/p2/m2) are scaled to metres per frame, but
    at the gate every neighbour is 4 frames away, a spacing training rarely sees. The knockout
    recipe, which drops them, stays the default.
  - **persistence and pct_depth depend on the frame set.** They are computed over the dump's
    frames: sparse labelled frames across a game in training, a dense stride-4 half at the gate.
    Not measured.
  - **v7 is pre-existing.** v7 was trained on stride-8 dumps and runs at stride 4 in every v7 arm
    (B, B_cal, the champion). This predates the gate; the `ef` normalisation was added for it.
- **Cost.** 008c's detection is about twice the declared GPU time. It is timed when it runs, and
  the gate ETA is updated from the measurement.

**Result:** pending (the GPU part runs at the Spencerport-to-Niagara boundary of B's gate chains,
about 02:00-04:00 on 12-06).

---

## EXP-BALL-78: a selector trained only on human labels, on B's candidates (pre-declared 2026-12-05)

**Why.** The gate runs B with the current selector (v7), which was not trained on clean labels and
was fitted to another detector's candidates (see EXP-BALL-73). B's scores are distributed
differently from the heatmap models', so v7 may rank B's candidates poorly. B's top-1 (dense SPC
window R15m .619) sits far below its candidate ceiling (.963), so the choice among candidates is
where B loses the ball.

**Method.** EXP-BALL-73's recipe, with the detector swapped. B's gate checkpoint
(`gate/B_final`, EXP-BALL-74's choice) proposes candidates on every human-labelled frame (balls and
not-visible) of the same 12 training games, with chain 2's tile geometry (560 px tiles, floor 0.05).
Then `eval_detector --cands-jsonl --gt-frames-only --also-novis --dump-cands`, then
`build_selector_labels --human-only`, `kill_test_selector` (v7's recipe), and `export_ball_selector`.
Held out as in EXP-BALL-73. The selector's held-out diagnostics use B's own dumps from item 012
(dense SPC stride-8 window and SPC-18k). About 1.5 GPU-hours (queue item 013).

**Measure (pre-declared).** Primary: the release gate on the three gate games. B's gate-chain
detections are re-selected with this selector (`gate_run.py B_selB`: ball_select and plan_camera
only, the same detections; queue item 014) and scored like every gate model. **Superseded
2026-12-05 ~13:00 by EXP-BALL-79:** B with v7 on raw scores is not a valid arm, so this
selector is compared with B_cal + v7 on held-out training games, and that rule picks B's gate
arm before any gate score exists. The adopt rule below was the original wording:
**Adopt** this selector with B if its pooled in-frame share is at least B with v7's. The pooled Wilson lower bound against
0.90 decides whether B_selB passes the gate, as for any model. **Amended 2026-12-05 (Mark):** B_selB
is B's gate arm (EXP-BALL-79's amendment). It passes when its pooled in-frame point estimate over the
three gate games is at least 0.90 (DECISIONS 2026-12-05); the Wilson interval is reported only. `kill_test_selector`'s held-out rows
are reported as diagnostics only. If it loses, B ships with v7 only if B with v7 passes. v7's
labelling provenance is then recorded as a known gap, as in EXP-BALL-73.

**Result:** pending.

---

## EXP-BALL-74: train arm B (RF-DETR Small, clean labels) to convergence before the release gate (pre-declared 2026-12-04)

**Why.** In chain 2, arm B beat every other arm on every Spencerport instrument after only about
3 epochs. Its training stopped at the chain's equal 90-minute cap (val EMA mAP50 .200, .257, .303,
.291 at epochs 0-3). Detector + tracker R5m/R10m/R15m on the dense SPC stride-8 window:
.597/.701/.784 against the current model's .269/.373/.433. (The SPC-18k tracker figures first quoted
here, .536/.655/.723 against .293/.385/.476, came from labelled-frames-only runs, where tracker rows
are not meaningful. See the chain 2 correction.) Gating an undertrained B
would spend about 50 GPU-hours on a model that is not finished.

**Run (pre-declared).** Same tiles (`tiles_link`), variant (Small, 512), batch 4 x accum 4, lr
1e-4, val set and seed as chain 2's B. Fresh start. Budget 40 epochs (about 18 min each on the
GTX 1060, so at most about 12 h). Early stop on val mAP50-95 (rfdetr's default monitor), patience
5 epochs, min delta 0.001.

**Converged** = the early stop fires inside the budget. If the budget runs out first, B is
reported as not converged and its best EMA checkpoint still goes to the gate, flagged.

**Then.** Same three detector-tier instruments and the stride-8 window as chain 2, so the change
from 3 epochs is measured. The best EMA checkpoint is exported to ONNX at 512 and gated through the
product chain. The product's box-query detector reproduces chain 2's geometry for B: 560 px
native-resolution tiles over the field band, resized to 512, floor 0.05, 12 px merge, top 20.
On CPU it matches all 40 of B's top-5 PyTorch candidates on 8 Spencerport frames within 3 px
(median 0.09 px; confidence within 0.031).

**Result (2026-12-05 11:40): converged; the gate uses stage 1's epoch 18.**

| run | best val EMA mAP50-95 | at epoch | last epoch |
|---|---|---|---|
| **stage 1** (`gate/B_conv`) | **0.1292** | 18 | 23 (early stop) |
| stage 2, LR / 10 (`gate/B_conv2`) | 0.1240 | 1 | 6 (early stop) |
| chain 2's B (`cleanlab/arms/B_rfdetr_small`) | 0.1159 | 2 | 3 (time cap) |

- Stage 1 climbed 0.1085, 0.1104, 0.1184, 0.1213 to 0.1292 at epoch 18, then stopped after 5 flat
  epochs. Stage 2 stopped inside its budget, so B is converged by the pre-declared definition.
- The 10x LR drop did not help. Every stage-2 epoch (0.120 to 0.124) sat below stage 1's best.
- Stage 1's epoch 18 beats chain 2's 3-epoch B by +0.013 val mAP50-95. Whether that helps on the
  pitch is measured by item 012, B on chain 2's instruments.
- Export: `gate/models/B.onnx` was exported from that checkpoint at 512. Torch against ONNX: 10 of
  10 top-5 candidates within 3 px and 0.05 confidence.
- Speed on the GTX 1060 with DirectML: 2,860 ms per 4K frame (60 tiles, 42 ms per tile, peak
  539 MB). On CUDA it was 1,755 ms. The ship requirement is about 1.1 s per detected frame on a
  laptop without a dedicated GPU, so B at this size is about 2.6x too slow even on the 1060. Speed
  is a separate track (EXP-DEV-3, EXP-BALL-75/76); the gate measures accuracy first.


**Checkpoint rule (pre-declared 2026-12-05, before epoch 6's metric; Orchestrator).** Chain 2's B
peaked at val mAP50-95 0.116 (epoch 2), on the same val set. If this run ends with its best val
mAP50-95 below that, the gate uses whichever of the two checkpoints has the higher val mAP50-95
(chain 2's `arms\B_rfdetr_small\checkpoint_best_ema.pth`, or this run's). The ONNX export and
parity step follow the chosen checkpoint, and the write-up says which one it was. Status at the
time of writing: epochs 0-5 gave 0.075, 0.088, 0.1085, 0.1084, 0.105, and epoch 6 was running.

**LR schedule finding and stage 2 (pre-declared 2026-12-05 ~03:55, before epoch 6's metric).**
This run uses rfdetr 1.12.1's managed `step` schedule with no `lr_drop` set. The default is
`lr_drop = 100` epochs, past the 40-epoch budget. No warm-up, so the LR is a constant 1e-4 (encoder
1.5e-4) for the whole run, confirmed per epoch in `metrics.csv` (`train/lr` 1e-4, epochs 0-5).
The step schedule's only decay is 10x at `lr_drop`. A plateau at a constant LR is therefore not
convergence, and stopping early would skip the decay that usually gives the last gain.

Fix (the Orchestrator's second option: move the drop to the plateau):
- **Stage 1** is this run as it stands. Its early stop marks the plateau.
- **Stage 2** fine-tunes from stage 1's best EMA checkpoint at a tenth of the LR: 1e-5, encoder
  1.5e-5. That is the same 10x decay the step schedule would have applied. Same tiles and val set,
  patience 5, min delta 0.001, budget 15 epochs.
- **Converged** means stage 2's early stop fires inside its budget.
- **Gate checkpoint:** stage 1's best, stage 2's best and chain 2's B are ranked by best val
  `val/mAP_50_95` on the same val set. The highest goes to the gate, and that extends the checkpoint
  rule above. The write-up names the chosen checkpoint and all three values.
- **Ranking metric (amended about 04:00, still before epoch 6's metric).** Each run saves
  `checkpoint_best_ema.pth`, chosen by the EMA model's val mAP, and that file is what would ship.
  So the three runs are ranked by their best `val/ema_mAP_50_95`, the number that belongs to the
  saved file. `val/mAP_50_95` is reported next to it. This also replaces `val/mAP_50_95` in the
  checkpoint rule above (chain 2's 0.116 is the non-EMA number).
---

## EXP-DEV-5: where a game's time goes end to end on an integrated-GPU laptop, and what overlapping work on the decoded frame buys (pre-declared and run 2026-12-05): detection is GPU-bound; the render was 5.1 h and drops to 0.85 h

**Question (Mark):** "Can we stream/use libraries/do multiple operations on the decoded frame? How
do we speed this up?" The target is DECISIONS 2026-12-04 (a 90-minute game in about 8 h on a laptop
with no dedicated GPU). EXP-DEV-4 owns what one frame of tiles costs and EXP-BALL-75 owns which
tiles run. This experiment owns everything around them: decode, colour conversion, tiling, upload,
post-processing, selection, camera planning and the render, and whether those can share or overlap
work.

**Machine:** the same i7-1270P / Iris Xe laptop as EXP-DEV-4 (on mains, same venv: OpenVINO 2026.5,
PyAV 19.0.2, whose FFmpeg has the d3d11va and qsv hwaccels). **Model:** B's 3-epoch checkpoint as
EXP-DEV-4's static batch-4 export (`b4.onnx`, the weights behind `gate/models/b_dev`). **Clip:** a
real 5-minute 8K HEVC segment of Spencerport gold 2 (2026-05-31, 7680x2160, 19.5 fps, 20 Mbps,
`RecM09_..._101244`, first half), not the 10 s bench clip.

**What the code does today (read before measuring):** the homegrown preset decodes the whole game in
`ball_detect` (every frame converted to BGR, though 3 of 4 are skipped at stride 4) and again in
`render` (every frame to RGB, CPU remap, libx264 1080p). Both run as a single serial loop with
PyAV's default decoder threading. `stitch_correct`, when the install has a stitch profile, adds a
third full decode and an 8K re-encode. `field_detect` (7 frames) and `phase_detect` (one seek every
12 s) each decode a small part.

**Measurements.** Each is wall-clock plus CPU utilisation: process CPU seconds over wall seconds,
out of 16 logical cores. GPU utilisation comes from the Windows GPU-engine counters. A game hour is
70,200 frames; a 90-min game is 105,300 frames, 26,325 detected at stride 4 and 13,163 at stride 8.
1. **Stage profile,** per frame and per game hour:
   - decode, with the decoder threading the product sets and with frame threads;
   - colour conversion, on every frame and on sampled frames only;
   - tiling, upload, inference (EXP-DEV-4's stack) and post-processing;
   - `ball_select` and `plan_camera` on a whole-game candidates file;
   - the render: decode, conversion, warp (cv2 and OpenCL), encode (libx264 and the hardware H.264
     encoders);
   - `stitch_correct`'s 8K re-encode, when enabled.
2. **Hardware HEVC decode** on the Iris Xe through PyAV (d3d11va, qsv), with frames to system memory
   as NV12, against software decode. Reported: decode fps for 8K and the CPU it frees. Then end to
   end, seconds per detected frame at 12 and 60 tiles (stride 4), for three inputs:
   - (a) EXP-DEV-4's stack: software decode, RGB conversion, CPU tiling;
   - (b) the same without the full-frame RGB conversion: tiles cut from the decoder's own YUV planes
     and converted in the GPU graph;
   - (c) hardware decode feeding (b).

   Zero-copy GPU frames (OpenVINO remote tensors) are checked for reachability from Python on
   Windows. On an iGPU the "upload" is a copy within the same DRAM, so its cost is measured, not
   assumed.
3. **Overlap:** decode, tile preparation and inference on separate threads (as in EXP-DEV-4's
   bench); decoder and OpenVINO thread and stream counts; whether the render can share the detection
   decode.

**Shared decode, assessed on numbers.** A render needs the camera path, which `ball_select` (a
whole-game Viterbi + RTS smoother) and `plan_camera` produce only after detection. A lookahead
buffer is costed in RAM (decoded 8K frames held for the lookahead) against the 6 GB budget. A
two-pass design is costed as the second decode's measured cost.

**Adopt rule (fixed before any run).** A change is adopted if it lowers the measured end-to-end time
per detected frame (or the render's per frame) by at least 5% and either:
- leaves detection output identical (candidates within 1 px and 0.01 score of the reference on the
  same frames; colour conversion in the graph is checked this way), or
- leaves the render visually the same (for encoder changes: same bitrate, checked by eye on saved
  frames).

Reported: each stage's time per game hour, each change's measured gain, and the projected hours per
90-minute game with tracked tiles (10-14) at stride 4 and 8 (detection plus render plus selection
and planning).

**Tool:** `training/cli/tile_runtime_bench.py`: new subcommands `decode` and `render`, and `e2e`
options for the YUV and hardware-decode inputs.

**Result (2026-12-05, all measured on this laptop, the Spencerport segment unless stated).**

**1. Stage profile.** Per frame, and per game hour (70,200 frames; 17,550 detected at stride 4):

| stage | how it runs | per frame | per game hour | CPU |
|---|---|---|---|---|
| decode, 8K HEVC | product default (PyAV slice threads) | 61.7 ms | 1.20 h | 0.7 cores |
| | frame threads (`thread_type AUTO`) | 25.0 ms | 0.49 h | 1.2 |
| | d3d11va, every frame to system memory | 22.5 ms | 0.44 h | 0.08 |
| | d3d11va, frames left on the GPU, every 4th downloaded | 11.6 ms | 0.23 h | 0.2 |
| | d3d11va, nothing downloaded (decode alone) | 4.1 ms | 0.08 h | 0.07 |
| colour conversion | BGR on every frame (product `ball_detect`) | +7.7 ms (slice) | +0.15 h | |
| | on sampled frames only | ~0 (hidden) | | |
| tiling + upload (uint8 tiles) | prep thread, 12 / 60 tiles | 11 / 50 ms per detected frame | 0.05 / 0.24 h | overlapped |
| inference (EXP-DEV-4 stack) | 12 / 60 tiles | 0.74-0.80 / 3.6-3.9 s per detected frame | 3.6 / 18 h | GPU-bound |
| post-processing (decode + merge) | callback, 12 / 60 tiles | 2 / 11 ms per detected frame | 0.01 / 0.05 h | |
| `ball_select` + `plan_camera` | synthetic whole game, 26,325 frames x 20 candidates, learned selector | 104 s + 3 s per 90-min game | 0.02 h | 0.7 |
| `phase_detect` sampling decode | seek every 12 s, decode to target (person model not counted) | 1.07 s per sample | 0.09 h | |
| render, product (`_render_video`, cv2) | serial: decode 82 + encode (libx264) 44 + warp 12 + RGB in/out 11 ms | 175 ms | 3.41 h | 1.4 |
| `stitch_correct` (only with a stitch profile) | 8K re-encode, libx265 at the source bitrate | 459 ms (encode alone) | 8.9 h | 7.0 |
| | the same, hevc_qsv | 52 ms | 1.0 h | 0.1 |

- **The game is decoded twice in full** (`ball_detect`, then `render`), three times with a stitch
  profile, plus `phase_detect`'s 450 seeks.
- **Measured product baseline:** `detect_video_candidates` with B batch 1 on DirectML runs 10.19 s
  per detected frame at 60 tiles (74 h per game). The render is 175 ms per frame (5.1 h per game).
  Both run decode serially with inference or warp; `ball_detect` converts all 4 frames to BGR for
  the 1 it runs.

**2. Hardware decode.** PyAV's own d3d11va hwaccel decodes this stream; nothing beyond PyAV is
needed. (qsv as an hwaccel finds no compatible stream; `hevc_qsv` as an encoder works.)
- Frames to system memory: 44.5 fps at 0.08 cores, against 40 fps on 1.2 cores for frame-threaded
  software. Most of that is the download: left on the GPU, the decode alone runs at 245 fps.
- Candidates are identical with hardware and software decode.
- **End to end, seconds per detected frame (stride 4, the EXP-DEV-4 stack):**

| input | 12 tiles | 60 tiles | CPU (12 tiles) |
|---|---|---|---|
| (a) software frame-threaded decode, RGB, CPU tiling | 0.744 / 0.762 | 3.67 / 3.91 | 0.8 cores |
| (b) software decode, YUV planes tiled, RGB in the GPU graph | 0.805 / 0.750 | | 0.6-0.9 |
| (c) d3d11va + (b) (NV12) | 0.755 / 0.743 | 3.66 | 0.37 |
| d3d11va, RGB | 0.750 / 0.759 | 3.62 | 0.44-0.55 |

- **Not adopted for detection:** every input runs within noise of (a). Detection is GPU-bound at
  64 ms per tile; decode (0.12-0.22 s busy per detected frame) is hidden behind inference on its
  own thread. Hardware decode frees about 0.5 core and nothing else.
- YUV in the graph also fails the identity check against RGB: median score -0.009, max 0.06,
  2.6 px (a colour-matrix difference).
- **Zero-copy GPU frames are not reachable from Python on Windows.** PyAV's GPU-resident d3d11
  frames have no DLPack or handle. OpenVINO's Python API offers only `VAContext` (Linux VA-API) for
  shared surfaces. On this iGPU, system memory and "GPU memory" are the same DRAM anyway.

**3. Overlap on the decoded frame.**
- **Detection:** decode, tile prep and inference on separate threads (EXP-DEV-4's bench) is what
  hides decode. The product's serial loop pays 4 x 69 ms = 0.28 s of decode + BGR per detected frame
  on top of inference (about 2 h per game at stride 4).
- **Render (adopted; this is the big gain).** Same geometry and warp (`_frame_view`,
  `_project_maps`), 400 frames:

| render | ms per frame | h per 90-min game | CPU |
|---|---|---|---|
| product (serial, slice decode, RGB, cv2 remap, libx264) | 175 | 5.1 | 1.4 |
| threads: decode / warp / encode, frame-threaded decode, libx264 | 71 | 2.1 | 5.9 |
| + h264_qsv encode | 44-51 | 1.3-1.5 | 2.6-3.9 |
| + warp the YUV planes directly (no RGB round trip) | 35-37 | 1.0-1.1 | 2.8-3.8 |
| **+ d3d11va decode** (d3d11va + YUV warp + h264_qsv, 1-2 warp threads) | **28-30** | **0.82-0.87** | **1.5-2.5** |

  - **Quality:** PSNR against a lossless render of the product warp is 33.6 dB for libx264
    (product), 35.5 dB for h264_qsv and 34.9 dB for h264_qsv with the YUV warp. The YUV warp alone
    is 42.9 dB from the RGB warp. All are at 8 Mbps.
  - By eye: same framing; libx264 keeps slightly more grass grain.
  - Vertical-stack comparison (top product, bottom adopted):
    `G:\pipeline_work\test\dev5\dev5_render_compare.mp4` on the server.
  - Moving the RGB conversion into the warp threads made it slower (60 ms): it contends for the
    GIL. The conversion stays on the decode thread, or (better) disappears with the YUV warp.
- **Running the render alongside detection** (a chunked selection would allow it): detection slows
  0.75 to 1.12 s per frame (0.67x), the render to about 0.54x. They share the package power, memory
  bandwidth and media engine. That saves about 0.3 h per game (under 5%), so it is not adopted.
- **One shared decode for detection and render is not worth it.**
  - A lookahead buffer costs 22 MB per held 8K frame (measured), so 1 GB holds 2.3 s of video and
    6 GB holds 14 s. `ball_select` is a whole-game Viterbi + RTS smoother, so no bounded lookahead
    reproduces it.
  - The second decode costs 0.08-0.44 h per game hour with d3d11va; the shared design would save
    at most that.
  - A two-pass design (detect, select, plan, then render with a hardware decode) is the cheap one.
- **`stitch_correct`, when enabled, should not re-encode the game.** Its per-row dx shift can be
  folded into the render's warp map and into the tile cut; that is no extra decode and no 8K encode.
  With the re-encode kept, hevc_qsv takes it from about 13.4 h to 1.5 h per game. Whether customer
  installs have a profile is not measured here.

**Backfill (Mark: "go back a few frames if we miss a ball"; asked via the orchestrator).** Making
the last K (4-12) skipped frames available again after a miss. GOP is 20 frames (1 s), no B-frames.
- **(a) Ring buffer of decoded frames:** holding references, with no copy.
  - RAM: +0.26 GB for 12 full 8K frames (22 MB each, measured). The field band alone would need a
    copy per frame, about 17 MB each.
  - Cost per backfilled frame: no decode, only the tile cut or conversion (6-20 ms) plus inference.
  - **Recommended.**
- **(b) Packets kept (5 MB for 2 GOPs), re-decoded from the previous keyframe by a second decoder.**
  - Each miss decodes 14-21 frames.
  - Per miss: d3d11va 0.50 / 0.59 / 0.67 s; frame-threaded software 0.67 / 0.79 / 0.88 s; slice
    0.76 / 1.11 / 1.24 s (K = 4 / 8 / 12).
  - That is 0.055-0.19 s per backfilled frame.
- **(c) Frames held on the GPU (d3d11va, `is_hw_owned`):**
  - 12 frames hold fine; the decoder's surface pool runs out at about 20.
  - Same DRAM as (a).
  - OpenVINO can't take them from Python, so each backfilled frame needs a 36-40 ms download.
  - No gain over (a).

**Projected hours per 90-minute game.** Adopted stack: EXP-DEV-4's detection (threaded decode)
plus the adopted render, sequential, plus selection and planning (0.03 h) and `phase_detect`'s
decode (0.13 h; its person model is not measured). Tracked tiles at 10-12 run as 12 (0.74-0.85 s per
detected frame, this experiment and EXP-DEV-4). At 14 they run as 16 (1.09-1.21 s, EXP-DEV-4).

| | detection | render | total, stride 4 | total, stride 8 |
|---|---|---|---|---|
| product today, full frame (measured parts) | 74 h | 5.1 h | ~80 h | ~43 h |
| adopted, 10-12 tracked tiles | 5.4-6.2 h (s4), 2.7-3.1 h (s8) | 0.85 h | **6.4-7.2 h** | **3.7-4.1 h** |
| adopted, 14 tracked tiles (runs as 16) | 8.0-8.9 h (s4), 4.0-4.4 h (s8) | 0.85 h | **9.0-9.9 h** | **5.0-5.4 h** |

**Conclusions:**
1. **Detection time is GPU inference (64 ms per tile).** Decode, conversion, tiling, upload and
   post-processing are hidden behind it once decode runs on its own thread. Hardware decode and YUV
   tiles only free CPU. The levers stay with EXP-DEV-4 (batching) and EXP-BALL-75 (fewer tiles).
2. **The render was the hidden cost:** 5.1 h per game, more than half the 8 h budget.
   - Adopted for the product: d3d11va decode, the warp done on the YUV planes, h264_qsv encode, and
     decode / warp / encode on separate threads. That takes 175 ms to 28-30 ms per frame (0.85 h per
     game) at equal or better PSNR.
   - Each step needs a hard failure, not a silent fallback, when the GPU path is missing (a
     no-Intel-GPU laptop falls back to frame threads + libx264, measured at 71 ms).
3. **`ball_detect`'s loop** should decode on its own thread with frame threads (or d3d11va) and
   convert only sampled frames: 0.28 s per detected frame, about 2 h per game at stride 4.
4. **8 h is projected, if tracked tiles hold in frame (EXP-BALL-75, not yet measured), at stride 4
   with 10-12 tracked tiles (6.4-7.2 h), and at stride 8 with up to 14 (5.0-5.4 h).** 14 tiles at stride 4 (9.0-9.9 h) misses it.
5. **Backfill:** a ring of the last 12 decoded frames, +0.26 GB.
6. `stitch_correct` with a profile would cost 13.4 h per game as built. Fold the shift into the
   render map and the tiles instead.

---

## EXP-DEV-4: running B's tiles more efficiently on an integrated-GPU laptop (pre-declared and run 2026-12-05): batching and on-GPU pre-processing give 1.5x; 8 h needs tracked tiles too

**Question (Mark):** "I'm more worried about inference time per frame - can you run other
experiments using the original B model locally to see if we can improve inference time by using
the model on tiles more efficiently?" The target is DECISIONS 2026-12-04: a 90-minute game in about
8 h on a laptop with no dedicated GPU, about 1.1 s per detected frame all in. The machine is that
laptop: i7-1270P, Iris Xe (96 EU), 32 GB, no NPU, on mains power, High performance plan.
EXP-BALL-75 owns which tiles run (tracked tiles, near-tile routing); this experiment owns what one
tile, or one frame's worth of tiles, costs.

**Model.** B's 3-epoch EMA checkpoint (the one behind `gate/models/b_dev`, written 2026-12-04
20:07), at RF-DETR Small 512. Every variant is exported from that checkpoint, so the accuracy
deltas are paired. Speed does not depend on training.

**Measurements.** Each is reported as **ms per frame at 60-tile equivalent** (the product geometry:
the field band in 560 px tiles, overlap 64, each resized to 512; 60 tiles on the bench frame),
median over at least 5 frames after 2 warm-up frames, on the Iris Xe and on the CPU where it
applies:
1. **Runtime and precision on the Iris Xe:** OpenVINO GPU fp16 and fp32; ONNX Runtime DirectML;
   ONNX Runtime with the OpenVINO EP (if a wheel for this Python exists).
2. **Batching and pipelining:** batch 1/2/4/8/16; asynchronous inference with several requests in
   flight; the CPU and the GPU running tiles at the same time.
3. **int8 that compiles on the iGPU:** NNCF settings that avoid the failing 1x1-convolution
   pattern (weight-only compression; excluding those layers from quantization; other presets).
4. **Tile geometry:** non-square strips (one input per row of tiles, e.g. 512x1536 or 640x2048),
   if the model exports at those shapes; less overlap; a smaller input (448, 384) with native-scale
   tiles; tiles that do not meet the field polygon are dropped.
5. **Model side:** fewer decoder queries (300 to 100 or 50) and fewer decoder layers at export;
   no post-processing on tiles with nothing above the floor.
6. **End to end on this laptop:** PyAV HEVC decode of 8K frames, tiling, inference and
   post-processing, overlapped, for the real seconds per detected frame.

**Accuracy instruments (paired against fp32 at the product geometry, same checkpoint):**
- **Tile set** (for 1-3 and 5): the 400 validation tiles EXP-DEV-3 used (even image ids, all
  with a ball), each 560 px tile resized to the input. Top-1 and top-5 within 10 px at the product
  floor .05.
- **Frame set** (for 4, and for the final stack): 300 frames of Spencerport gold 2 (2026-05-31,
  held out of B's training), spread evenly over its human ball labels inside the field band. Each
  frame is cut and merged the way the variant does it (`detr_detector.merge`, 12 px, top 20). Top-1
  and top-5 within 10 px of the label.

**Adopt rule (fixed before any run).** A change is adopted if it is faster and loses at most 1
point of top-5 (and is reported with its top-1) on its instrument against the fp32 reference. The
best combined stack is the adopted changes together, re-measured together on the frame set and on
the bench frame. Reported: ms per frame on the Iris Xe, and hours per 90-minute game at stride 4
(26,285 detected frames) and stride 8 (13,143), full frame and with EXP-BALL-75's tracked-tile
reduction (about 10-14 tiles per frame), using the end-to-end per-frame cost, not inference alone.

**Tool:** `training/cli/tile_runtime_bench.py` (`export`, `frames`, `acc`, `e2e`). OpenVINO 2026.5,
ONNX Runtime 1.24, rfdetr 1.12.1. Per-inference times are medians after a 4 s warm-up. The first
run after the GPU idles reads up to 2x slow, so short warm-ups overstate the cost. EXP-DEV-3's "91 ms"
was close to warm.

**Result 1: runtime, precision, batching (Iris Xe unless stated, ms per 512 tile).**

| setting | ms per tile | per frame (60 tiles) | tile-set top-1 / top-5 |
|---|---|---|---|
| fp32 reference (OV CPU or GPU f32) | 145 (GPU f32) | 8.7 s | .533 / .683 |
| OV GPU fp16, batch 1 (the product today, through OV) | 87-88 | 5.2 s | .538 / .683 |
| OV GPU fp16, 2 or 4 async requests, batch 1 | 81-88 | 4.9-5.3 s | |
| **OV GPU fp16, batch 4** (static batch at export) | **63-65** | **3.8 s** | same graph |
| batch 2 / 8 / 16 | 68 / 64 / 68 | | |
| ORT + OpenVINO EP, GPU FP16, batch 4 | 65 | 3.9 s | |
| ORT DirectML, batch 1 / 4 | 155 / 161 | 9.3 s | |
| weight-only int8 (NNCF), GPU fp16 | 92 | 5.5 s | .530 / .673 |
| int8 (NNCF PTQ, projector 1x1 convs left in float), GPU fp16 | 70 | | **.003 / .003 (broken)** |
| same int8, GPU f32 | 112 | | .528 / .665 |
| same int8, CPU | | | .528 / .680 |
| GPU fp16 batch 4 + CPU int8 (4 or 8 threads) at once | 66-68 combined | | |

- **Batching is the runtime lever: 87 to 64 ms per tile (-27%), at no accuracy cost** (same
  weights, same graph). It needs a static-batch export; OpenVINO cannot reshape this graph's batch
  (the class-token concat is batch 1).
- **fp16 costs nothing:** frame set top-5 .397 against fp32 .390 (+2 frames, -0).
- **int8 does not help on the Iris Xe.** Leaving the projector's 1x1 convolutions in float
  avoids EXP-DEV-3's compile failure (`ConvertWeightCompressedConv1x1ToMatmul`), but the model is
  no faster than fp16 (70 against 65 ms). With fp16 activations its output is garbage, and with fp32
  activations it is as slow as fp32. Weight-only int8 is slower. Calibrating took 43 min on the CPU,
  so the broken layer was not narrowed down: even when it works, it is not faster.
- **The CPU and the iGPU do not add up.** They share the package's power and memory bandwidth: with
  the CPU running int8 tiles, the GPU slows from 65 to 77-88 ms, for 66-68 ms per tile combined.
- **Fewer decoder queries or layers buy nothing:** 300 to 100 or 50 queries 84-86 ms, 3 to 1 or 2
  layers 83-90 ms, against 84-88 (batch 1). The ViT backbone is the cost.
- **ORT's OpenVINO EP matches native OpenVINO,** but on Windows it silently runs on the CPU (1.4 s
  per tile, provider list "CPU" only) unless `onnxruntime.tools.add_openvino_win_libs` puts the
  OpenVINO DLLs on the path. Any product use must hard-fail on that fallback.

**Result 2: cost scales with input pixels.** At batch 4: 512 px 63 ms, 448 px 48, 384 px 37, which
is about 0.24 µs per input pixel at every size. Strips are no cheaper per pixel (batch 1: 512x1024
168 ms, 512x1536 316, 512x2048 447, 640x2048 583, against 2 x 84, 3 x 84, 4 x 84). So the only geometry
levers are fewer tiles or a lower scale.

**Result 3: geometry on the frame set** (300 Spencerport frames, fp16, top-1 and top-5 within 10 px;
lost/gained = frames whose top-5 hit changed against fp32):

| geometry | tiles | top-1 | top-5 | lost / gained | top-5 within 20 px |
|---|---|---|---|---|---|
| fp32, product (560, overlap 64, 15 x 4) | 60 | .220 | .390 | | .480 |
| fp16, product, resize + normalise on the GPU | 60 | .220 | .390 | 0 / 0 | .477 |
| control: 15 x 4 spread evenly (same count, other placement) | 60 | .200 | .387 | 14 / 13 | .473 |
| 14 x 4, polygon filter | 54 | .233 | .363 | 18 / 10 | .447 |
| 16 x 3 | 48 | .233 | .367 | 16 / 9 | .457 |
| 14 x 3 (fit, overlap >= 48; band 1579 px tall) | 42 | .220 | .363 | 16 / 8 | .447 |
| 14 x 3, polygon filter | 40 | .220 | .363 | 16 / 8 | .447 |
| 640 px tiles to 512 (scale 0.8), 12 x 3 | 36 | .230 | .347 | 20 / 7 | .430 |
| 560 px tiles to 448 (scale 0.8), product grid | 60 (77% of the pixels) | .210 | .353 | 17 / 6 | .437 |

- **No geometry change meets the adopt rule.** Every one loses 2.3-4.3 points of top-5, while
  top-1 holds or rises. The placement control shows the churn is large (27 of 300 frames change
  either way at equal tile count, net 0). The fewer-tile settings all net -7 or -8 frames, and scale 0.8 nets -11 to -13 (42 tiles:
  16 against 8, p about 0.15 alone, but every variant points the same way).
- The product tiler spends a fourth row of tiles on 27 px of band (1579 px tall against
  3 x 496 + 64). An even 3-row fit covers it with 42 tiles at about 50 px overlap, but loses the
  2.7 points above. The polygon filter drops only 2-3 tiles on this game, the bands being mostly field.
- Scale 0.8 (both ways) loses more (3.7-4.3 points). It is not a lever.

**Result 4: end to end on this laptop** (PyAV HEVC 8K decode of every frame, tiling, inference,
merge; threads overlap; seconds per detected frame, steady state, bench clip):

| stack | tiles | stride 4 | stride 8 |
|---|---|---|---|
| batch 1, CPU resize/normalise (the product's way) | 60 | 6.04 s | |
| batch 4, CPU resize/normalise | 60 | 4.81 | 4.54 |
| **batch 4, resize/normalise on the GPU, 2 requests in flight** | 60 | **3.64-4.03** | **3.82** |
| same | 10 (runs as 12: batch padding) | 0.82 | 0.82 |
| same | 12 | 0.85 | |
| same | 14 (runs as 16) | 1.21 | 1.09 |

Decode is not the bottleneck: decode + tiling alone runs at 0.41 s per detected frame with CPU
normalisation and 0.13 s with GPU normalisation, overlapped. The CPU normalisation (60 float tiles) was
costing the GPU through the shared power budget: 4.81 against 4.03 s.

**Hours per 90-minute game on the Iris Xe laptop** (26,285 detected frames at stride 4, 13,143 at
stride 8; end-to-end cost, nothing added):

| stack | stride 4 | stride 8 |
|---|---|---|
| today's way (batch 1, CPU pre-processing), full frame | 44 h | 22 h |
| **best stack, full frame (60 tiles)** | **27-29 h** | **14 h** |
| best stack + EXP-BALL-75 tracked tiles (10-14 tiles) | 6.0-8.8 h | 3.0-4.0 h |

**Conclusions:**
1. **Adopted:** a static batch-4 export, resize and normalisation inside the GPU graph (uint8 tiles
   in), and 2 requests in flight. That is 1.5x end to end at no accuracy cost (frame set 0 lost / 0
   gained). Full frame is still about 3.5x over the 8 h budget.
2. **Not adopted:** int8 on the iGPU (not faster; broken at fp16), CPU+GPU split (no gain), fewer
   queries or decoder layers (no gain), strips (no gain per pixel), fewer or larger tiles and scale
   0.8 (2.3-4.3 points of top-5).
3. **The 8 h laptop requirement is projected only with EXP-BALL-75's tracked tiles on this stack, if
   tracked tiles hold in frame (not yet measured):** about
   10-12 tiles per frame at stride 4 (6-6.2 h), or up to 14 at stride 8 (4 h). Tile counts should be
   rounded to the batch (4), or the tracked path should use a batch-2 export (68 ms per tile), since a
   10-tile frame runs as 12.
4. **For the product** (`detr_detector` runs batch 1 through ORT): run B through OpenVINO (native,
   or the ORT EP with its DLLs loaded and a hard failure on CPU fallback) with a batch-4 export and
   on-device pre-processing. DirectML is 2.4x slower than OpenVINO on this GPU.

---

## EXP-BALL-75: tracked tiles and near-tile routing for B (pre-declared 2026-12-05)

**Question.** Can B run on far fewer tiles per frame at nearly full-frame accuracy, enough to
bring a 90-minute game inside 8 h (DECISIONS 2026-12-04) on an integrated-GPU laptop, a
Snapdragon X Elite or a 2024+ phone? Two ideas from Mark, tested alone and together:
1. **Tracked tiles:** "see how well it works with tiles close to the previous ball location,
   using time since previous detection to determine when to do a full frame sweep."
2. **Near-tile routing:** "maybe use a faster model for the closer tiles, and a slower+more
   detailed one for far tiles when we need to."

**Method (CPU replay, no GPU).** `training/cli/tile_policy_sim.py`. B is a tiled box model
(`detr_detector`: the field band in 560 px tiles, overlap 64, each resized to 512, 60 tiles on
Spencerport). Detection in one tile does not depend on the others, so a run on a subset of tiles
yields the full-frame candidates inside those tiles. The replay keeps only those candidates per
frame. Caveat: the dumps are merged across tiles and cut to the top 20 per frame, so a small
window can miss a weak duplicate it would have kept; the replay is very slightly pessimistic.
It then scores the production tracker (`track_ball`) against human GT in meters (R5/R10/R15,
the same gates as `roi_tracking_sim`/`eval_detector`, near/far split at an expected 8 px ball).
Cost is tiles run per detected frame, with a routed tile counted at its cheap model's cost.

- **Tracked-tile policy (causal).** Up to `k` ball hypotheses. Each one is the last confident
  detection (score >= `conf`), its velocity and the time since that detection, `dt`. Between
  sweeps, only the tiles that intersect a disk of `r0 + v*dt` meters run, centred on the
  constant-velocity prediction (meters to px through the expected ball size there). A full sweep
  runs when the freshest hypothesis is older than `t_sweep`, and at least every `p_sweep`.
  With no hypothesis, a sweep runs every `backoff` seconds and nothing runs in between (dead
  ball, ball out of view). A hypothesis unconfirmed past `t_sweep` is dropped at the sweep; the
  strongest free candidates seed new ones (a replacement needs +0.15 score).
- **Grid (tracking):** `conf` {0.25, 0.4} x `r0` {3, 6} m x `v` {10, 25} m/s x `t_sweep`
  {0.5, 1, 2} s x `p_sweep` {2, 5 s, none} (only above `t_sweep`) x `backoff` {0, 1 s} x `k`
  {1, 2}: 256 settings.
- **Routing:** a tile whose expected ball diameter at its centre is at least `near_px` {10, 12,
  14} takes its candidates from a cheaper model. Cheap models: (i) hn4 (the current heatmap
  model; whole-game Spencerport stride-4 dump exists), cost 0.45 B tiles per 560 px tile on the
  Iris Xe (EXP-DEV-3: hn4 627 ms per 1552x2560 strip against B's 91-131 ms per tile; not
  measured on NPUs). Its scores run about twice B's (median top-1 .85 against .47), so it is
  scaled by {0.5, 0.35} before tracking. (ii) B on 1120 px source tiles resized to 512 (half
  resolution, a quarter of the tiles, so cost 0.25), from two GPU dumps queued for this
  (the SPC stride-8 window, about 02:00 on 12-05; whole Spencerport at stride 4 with converged B,
  about 12-07).
- **Combined:** the tracking grid crossed with the best routing setting for each cheap model
  (chosen by the routing-alone rule below).

**Instruments.**
1. **Decides:** Spencerport gold 2 (2026-05-31, held out of B's training), all active play at
   stride 4 with converged B. Source: B's release-gate chain `detections.json` (about 23:30 on
   12-05), and hn4's whole-game dump on the same frame grid. GT: the game's human ball labels.
2. **Confirms the chosen setting:** the product chain's in-frame share (`ball_select` +
   `plan_camera` from the policy's `detections.json`, then `render_gate`'s per-frame view) on
   Spencerport, and on Niagara Falls and Chili Vortex once their gate chains and truth sets exist.
3. **Preliminary, decides nothing:** the SPC stride-8 window (g 3392-9388, 3-epoch B, 133 GT;
   the full-frame replay reproduces chain 2's tracker .597/.701/.784 as .602/.707/.789). At
   stride 8 a hypothesis ages twice as fast per detected frame.

**Hours per game.** Tiles per frame x ms per tile x 1.15 (pre/post) x 26,285 detected frames,
with EXP-DEV-3's per-tile times: Iris Xe 91-131 ms, X Elite NPU 32-39, Snapdragon 8 Gen 3 29,
8 Elite 15-21. The 8 h budget allows about 7-10 tiles per frame on the Iris Xe, 24-30 on the
X Elite, 33 on an 8 Gen 3 phone, and the full 60 on 2025 phones. Decode (about 1.1 h per game on
the laptop CPU) runs beside the accelerator and is not added.

**Adopt rule (fixed before any run).** On instrument 1, the adopted setting is the cheapest one
(tiles per frame) whose tracker R10 and R15, on all GT and on far GT, are each within 3 points of
full-frame B on the same frames. It must then hold on instrument 2: an in-frame share within 2
points of full-frame B's on each game where it can be measured. If it fails, the next cheapest
qualifying setting is tried. The Pareto front (tiles against R15) is reported for tracking
alone, routing alone and both. The adopted setting's hours per game are reported per device; a
device meets the requirement only if they are at most 8 h.

**Added 2026-12-05 02:40, before any whole-game run.**
- The setting chosen on Spencerport is frozen. Niagara Falls and Chili Vortex confirm it with no
  re-tuning.
- Stride is half the speed budget, so the chosen setting and full frame are also scored at stride
  8, on every second frame of the stride-4 gate dump: the tracker R10/R15 and the product chain's
  in-frame share. Until Mark has labelled the 200-frame truth sets, in-frame uses Spencerport's
  existing human ball labels in active play. Those labels are not a time-uniform sample, so the
  figure is used only for the paired comparison against full frame.

**Added 2026-12-05, after EXP-DEV-4 and before any whole-game run: the Iris Xe cost is measured,
not estimated.** EXP-DEV-4's best stack (OpenVINO GPU fp16, static batch 4, pre-processing on the
GPU) runs a frame's tiles in batches of 4, so each frame's count rounds up to a multiple of 4. The
tool reports `iris_s`, the mean over frames of 0.08 + 0.064 x (tiles rounded up to 4) seconds, or
0.13 s (decode only) for a frame that runs no tile. That fits EXP-DEV-4's measured end-to-end 12 /
16 / 60 tiles = 0.85 / 1.09-1.21 / 3.64-4.03 s (fit: 0.85 / 1.10 / 3.92). `iris_h` is that times the
game's detected frames. **"Cheapest" in the adopt rule now means lowest `iris_s`**, not mean tiles.
The NPU and phone hours stay on EXP-DEV-3's per-tile figures, with no batching assumed.

Preliminary window, re-costed this way (stride 8, so 13,143 detected frames per game): full frame
3.92 s per frame, 14.3 h. Tracked pick 1.08 s, 3.9 h. Tracked + B at 1120 on near tiles 0.82 s,
3.0 h. Stride 4 doubles the frame count; whether the per-frame cost then falls (each window covers
half the motion) is measured on the whole game.

**Added 2026-12-05 (Mark: "Yes, keep experimenting!"), before any whole-game run: graded
scales and a near-band model.**
- **Graded scales.** Each 560 px tile of the product grid gets a source scale from the expected
  ball size at its centre. It runs at the largest source tile in {560, 840, 1120, 1680} (each
  resized to 512) that keeps the ball at least `m` px at the model input (ball px x 512 / source
  px). Grid: `m` {4.5, 5.5, 7}, alone and with the tracked grid. Cost per 560 tile is (560 /
  source px)^2: 1, 0.44, 0.25, 0.11. On Spencerport the 4 tile rows have median expected balls of
  about 6 / 10 / 15 / 16 px (ranges 4.6-9.2, 8.5-14.5, 13.2-20.4, 13.5-20.7). The replay takes
  each scale's candidates from a whole-band dump at that scale, inside the 560 tiles assigned to it.
  **GPU dumps needed** (3-epoch B, SPC stride-8 window, same producer as 1120 with the overlap
  scaled): 840 px / overlap 96 (20 tiles per frame, about 10 min) and 1680 px / overlap 192
  (5 tiles, about 3 min). The whole-game versions with the final B are queued only if the window
  shows a gain over the 560/1120 split.
- **Near-band model, bound first (CPU, now).** The same replay with the near tiles (>= 12 px)
  free: B at 1120's candidates at cost 0. Any cheaper near-band model is worth at most this saving
  at B-at-1120 accuracy. If the bound saves less than 0.1 s per frame on the tracked pick, the
  near-band model is not pursued for speed.
- **Near-band model (EXP-BALL-76's family, if the bound is worth it).** A small heatmap model or
  detector at reduced resolution, run only on the near tiles, owned by EXP-BALL-76. It replaces B
  at 1120 on those tiles if it costs less and loses no more than 1 point of near R15 and none of
  all R15 in the replay. **Amended 2026-12-05 (wording only; nothing was trained):** this entry
  first said the model was trained on B's outputs plus human labels. Under the clean-label rule,
  any near- or far-band model is trained on human labels only. Other models may propose hints
  that a person confirms, as in the 2026-12-04 review, but no model is trained on B's outputs as
  targets.
- **Bound result (window, stride 8):** making the near tiles free takes the tracked pick from 0.824
  to 0.729 s per frame (3.0 to 2.7 h at stride 8), a 0.095 s saving. That is under the 0.1 s bar, so
  **a near-band model is not pursued for speed on the tracked path.** Most tracked frames run a
  window of a few tiles, which batch padding rounds up anyway. Without tracking it would matter:
  full frame with B at 1120 on near tiles takes 2.38 s, and with the near tiles free 1.87 s.

**Added 2026-12-05 (Mark, via the Orchestrator), before any whole-game run: adaptive stride.**
The tracked policy also picks the next detected frame. After a frame where a hypothesis was
confirmed and the ball moves slower than `v_slow` m/s (its velocity through the local px per
meter), the next detection is `gap_slow` frames later. Otherwise it is the base stride of 4.
The replay runs on the stride-4 dump, so "fast" cannot go below 4. Grid: `gap_slow` {8, 12} x
`v_slow` {3, 8} m/s, crossed with the 10 cheapest tracked settings that meet the adopt rule at
stride 4 on Spencerport (or the 10 best-R15 ones, if fewer than 10 qualify). Scoring:
- **Tracker:** each GT frame is scored at the nearest detected frame within the largest gap. This is
  pessimistic for sparse frames, since the product interpolates between them.
- **Product chain:** `ball_select` upsamples to every frame, so the in-frame share scores stride
  fairly. It decides between the chosen fixed-stride and adaptive settings.
- **Cost:** `iris_s` per detected frame times the detected frames, with decode (0.13 s per stride-4
  frame) as the floor.
The same adopt rule picks the setting. It is reported with tracked and routing as the best
combined setting in hours per game.

Plumbing check on the stride-8 window (gaps 16 and 24 frames, so 0.8-1.2 s; decides nothing):
the results are erratic. Tracked + B at 1120 on near tiles, `gap_slow` 16, `v_slow` 3: R15 .835
(unchanged), 65% of frames detected, 2.3 h against 3.0 h at stride 8. The other three adaptive
variants of the same setting score R15 .65-.67. Tracked alone swings from .33 to .71. Each
detection also costs more, because the windows grow with the longer `dt`. On 133 labels and gaps
this long, nothing can be read from it. Spencerport at stride 4 (gaps 8 and 12) and the in-frame
share decide.

**Added 2026-12-05 (Mark: "I would be ok with being able to go back a few frames if we miss a
ball"), before any whole-game run: backfill.** The trigger is a detection after a skipped
stretch: the previous detected frame confirmed the ball and this one does not. The policy then
goes back and detects skipped stride-4 frames, up to `K` frames before the miss. It uses windows
only, seeded from the last confirmed position, and their radius grows with the time since it.
- **Sequential** runs forward from the last confirmed frame and stops at the first frame that
  does not confirm (the moment of loss).
- **Bisection** probes the middle skipped frame. If that frame confirms, it moves to the later
  half; if not, to the earlier half.
The state then carries forward from the last confirmed frame, re-applying the miss frame's
candidates (no new inference), and the policy continues. Each backfilled frame costs its tiles
(EXP-DEV-4 model) plus a re-decode/buffer cost per frame, `--backfill-extra-s`. That cost is not
measured yet (the pipeline-profile worker is measuring it). Until then rows are reported at 0 and
0.2 s, and the decision uses the measured value.
Grid: `K` {4, 8, 12} frames x {sequential, bisection} plus no backfill. Because backfill is what
makes long gaps safe, `gap_slow` gains {16, 24} (the full set is {8, 12, 16, 24}), x `v_slow` {3,
8}. All of this is crossed with the same 10-setting tracked shortlist and picked by the same rule.

Plumbing check on the stride-8 window (decides nothing):
- The restructured replay reproduces every earlier row exactly.
- Backfill detects 2-7% extra frames.
- Sequential and bisection are identical, because only 1-2 frames are skipped per miss.
- Accuracy is erratic: each variant moves R15 by -30 to +20 points depending on `gap_slow` and
  `v_slow`. One example: tracked + B at 1120 on near tiles, `gap_slow` 24, `v_slow` 8, backfill 16
  frames, detects 43% of the frames at R15 .835 (unchanged), 1.9 h per game at stride 8 against
  3.0 h at fixed stride 8.
- The tracker on 133 labels swings with a few frame choices, so only the whole game can rank these.

**Finding while testing the in-frame instrument (2026-12-05): selector v7 mis-selects on B's raw
scores.** Setup: the SPC stride-8 window (133-134 human labels in active play), with the product's
`ball_select` (`selector_v7.npz`), `plan_camera` and the render view at defaults, on full-frame
candidates:

| candidates | in frame |
|---|---|
| hn4 | .918 |
| B (3-epoch), raw scores | **.135** |
| B, scores x 1.8 | .850 |
| B, scores x 2.5 | .887 |

With raw scores the selected trajectory stays at x 6351-7649, while the labelled ball spans x
2357-7274. v7 was fitted on heatmap-scale scores (median top-1 .85, against B's .47), so it needs
B's scores calibrated, or a selector of its own, before any B in-frame number means anything. The
detector is not at fault: on the same window B's tracker R15 is .789. B's gate chains run with v7
(raised with the Orchestrator and the gate worker). Their detections stay valid; only `ball_select`
and `plan_camera` need re-running. EXP-BALL-75's in-frame comparisons are paired, and they use
whatever selector the gate settles on.

**The tracker metric does not predict the product chain for windowed policies (window, v7
with B's scores x 2.5 as a stand-in calibration, 133 labels):**

| policy | tiles | tracker R15 | in frame |
|---|---|---|---|
| full frame | 60 | .789 | .887 |
| tracked pick | 14.2 | .835 | **.737** |
| tracked + B at 1120 on near tiles | 10.2 | .835 | .805 |
| same + `gap_slow` 24, `v_slow` 8, backfill 16 | 6.9 | .835 | .865 |

`track_ball` gains from windows that hide distractors, but `ball_select` loses up to 15 points.
So the in-frame step of the adopt rule is the binding one. **Added before any whole-game run:**
the in-frame confirmation walks the tracker-qualifying settings from cheapest, up to 40 of them.
If none passes, it runs on the tracker Pareto front instead, and the cheapest setting within 2
points of full frame in frame is reported, marked as found by this fallback. Until the gate
freezes B's selector arm (B_cal + v7 or B_selB), in-frame is reported for both.
**Amended 2026-12-05, before any whole-game run:** the gate ships B_selB only (DECISIONS
2026-12-05). EXP-BALL-75's adopt decision therefore uses B_selB in frame. B_cal + v7 is reported
for information only, since v7 was trained on another model's track.

**Added 2026-12-05 after the program review, before any whole-game run: the instrument is the whole
game.**
- **The 5-minute window decides nothing.** Window results, including the low-resolution pass's
  first numbers, are reported only as "directional".
- **The decision run is whole Spencerport on Mark's labels (CPU, 12-07).**
  - Inputs: B's gate-chain detections (the full-detail 560 tiles), the 1120 dump (item 011) and
    the 1680 dump (item 040).
  - Arms, each through the adopt rule:
    - tracking;
    - routing (near tiles to 1120, graded scales);
    - the low-resolution proposal pass;
    - stride 8 against 4;
    - adaptive stride with backfill.
  - Scoring: in frame with B_selB is the decision instrument; the tracker R-values are a
    diagnostic.
- **Every arm's result is split by band (near / mid / far by field depth, thirds of the
  near-to-far line).** This shows directly whether the low-resolution pass proposes only near
  balls: at 1680 px tiles a far ball is about 1.4-2.8 px at the 512 input. The band split
  covers the proposal hit rate (a proposal within 3 m of the label), tracker R15 and in-frame.

**Measurement (i), CPU, pre-declared: B's recall against the ball's size at the model input, by
band.**
- Data: the window dumps of the 3-epoch B at 560, 840, 1120 and 1680 px tiles (each resized to
  512), scored against the window's human labels.
- Per label, the expected ball diameter at the model input is the ball's source diameter at the
  label, from the field geometry (0.22 m), times 512 over the tile size.
- Reported per scale and band, in input-diameter bins (< 3, 3-5, 5-8, 8-12, >= 12 px):
  - the candidate ceiling, any candidate within 1, 3 and 5 m;
  - top-1 within 5 m among candidates scoring >= 0.25.
- Use: it sets each band's scale. The coarsest scale whose ceiling R5 is within 3 points of 560's
  in that band can serve that band; a far or coarse model must reach the far bins.
- It is re-run on the whole game when 011 and 040 land.

**Measurement (ii), speed only, pre-declared: a light public-pretrained convolutional detector on
the Iris Xe.**
- No training and no labels.
- Models: two licence-compatible (Apache-2.0) COCO-pretrained light detectors, YOLOX-Tiny and
  NanoDet-Plus-m, exported to ONNX.
- Settings: OpenVINO GPU fp16 at batch 1 and 4, inputs 416, 512 and 640, zero input
  (`device_bench tile`). B is measured in the same session at 512 batch 4 as the reference.
- Reported: ms per tile, and ms per megapixel of model input against B.
- Constraints: about 10 minutes, with at least 3 GB free on the laptop, under the heavy-run lock.
- Follow-up: if a model is at least 3x cheaper per megapixel than B, a training on human labels
  only (far or coarse band) is proposed, not run: with B on mixed source scales, about 7-8 GPU-h
  after the gate.

**EXP-DEV-1 check (D-FINE on the Iris Xe).** Result 1 lists D-FINE-S at 59 ms per tile but 8.33 s
per frame. 60 tiles x 59 ms is 3.5 s, and pre/post is 10-17% of the frame on every device, so
the two cannot both hold. Every other model's pair is consistent: RF-DETR-S is 60 x 131 ms = 7.9
s against 10.67 s, and the 1060 D-FINE is 1.56 s against 1.88 s. EXP-DEV-1's raw output files are
not recorded. D-FINE is re-measured in measurement (ii)'s session (`device_bench run` and `tile`,
same model and settings) and the wrong cell is corrected here.

**Result of measurement (ii) (2026-12-05, 21:28-21:35, i7-1270P / Iris Xe, OpenVINO 2026.5 GPU
plugin, fp16 by default; held the heavy-run lock).**
- Method: each setting is its own process, 4 s of warm-up then 20 s sustained on random input.
  Load was sampled once a second (Windows counters, plus the process tree's working set).
- B and C are the gate's exports (`gate/models/B.onnx`, `C.onnx`). The two light detectors are
  their official COCO ONNX releases.
- GPU % is the bench process's 3D-engine utilisation. Temperature is the ACPI zone THM0, the only
  one exposed: 86-89 C throughout, so it does not separate the settings. Windows exposes no
  package power here (the Power Meter counter reads 0).

| model, input, batch | ms per call | **ms per tile** | **ms per input MP** | GPU % mean (max) | CPU total % mean / busiest core % mean (peak) | process RAM peak MB | GPU shared MB |
|---|---|---|---|---|---|---|---|
| B (RF-DETR-S), 512, 1 | 92.0 | **92.0** | **351** | 79 (90) | 9.8 / 29 (51) | 604 | 1,292 |
| B, 512, 4 (EXP-DEV-4's static batch-4 export) | | 63-65 | about 244 | | | | |
| D-FINE-S (C), 640, 1 | 43.5 | **43.5** | **106** | 67 (73) | 10.8 / 43 (61) | 606 | 1,297 |
| D-FINE-S (C), 640, 4 | 179.7 | 44.9 | 110 | 83 (97) | 11.9 / 44 (89) | 1,179 | 1,862 |
| YOLOX-Tiny, 416, 1 | 10.6 | 10.6 | 61 | 53 (58) | 10.4 / 49 (77) | 394 | 1,219 |
| YOLOX-Tiny, 416, 4 | 40.9 | 10.2 | 59 | 66 (77) | 16.5 / 65 (100) | 460 | 1,280 |
| YOLOX-Tiny, 512, 1 | 13.3 | 13.3 | 51 | 56 (61) | 10.9 / 43 (80) | 364 | 1,180 |
| **YOLOX-Tiny, 512, 4** | 44.1 | **11.0** | **42** | 68 (75) | 11.1 / 33 (61) | 532 | 1,344 |
| YOLOX-Tiny, 640, 1 | 18.8 | 18.8 | 46 | 60 (65) | 10.8 / 37 (77) | 373 | 1,194 |
| **YOLOX-Tiny, 640, 4** | 68.8 | **17.2** | **42** | 70 (78) | 10.6 / 38 (61) | 643 | 1,480 |
| NanoDet-Plus-m, 416, 1 | 9.6 | 9.6 | 56 | 43 (47) | 10.3 / 40 (67) | 344 | 1,197 |

- **Shapes that failed:**
  - NanoDet-Plus-m's release export has its head reshapes fixed at 416 and batch 1, so other
    shapes need a re-export.
  - B's static export does not reshape to batch 4 (EXP-DEV-4 exported a separate batch-4
    model).
- **System load:** CPU stays at about 10% of the machine (one core 30-65% busy feeding the GPU)
  for every model, so a detector of any of these sizes leaves the CPU free for decoding.
  - The light models do not fill the GPU at batch 1 (43-60%); batch 4 lifts them to 66-70%.
  - System free RAM never fell below 5.3 GB.
- **Per input pixel, YOLOX-Tiny costs 5.8x less than batch-4 B, and 8.3x less than B in the same
  session.**
  - That passes the pre-declared 3x bar.
  - On product tiles, 560 px tiles resized to 640 keep a far ball at about 5 px. That costs 17.2
    ms per tile against B's 63-65: 3.7x per tile. A 60-tile frame is about 1.0 s of inference on
    the Iris Xe, against B's 3.9 s, before any tracking.
  - D-FINE-S is 2.2-3.3x cheaper than B per pixel, under the bar.
- **Phone paths (checked 2026-12-05):**
  - Qualcomm AI Hub publishes NPU (QNN) builds of YOLOX, with a Snapdragon 8 Gen 3 profile on the
    NPU (https://huggingface.co/qualcomm/Yolo-X).
  - It also publishes D-FINE (https://huggingface.co/qualcomm/D-FINE) and RF-DETR, B's
    architecture (https://huggingface.co/qualcomm/RF-DETR).
  - NanoDet-Plus documents only an ncnn route (CPU or Vulkan GPU, `demo_android_ncnn`); no NPU
    path was found.
  - Core ML is not checked for any of them.
  - So YOLOX-Tiny, not NanoDet, is the light candidate for the phone case too.
- **What this leaves open:** accuracy. These are speed-only numbers on COCO weights. Measurement
  (i) shows that far balls need about 4-5 px at the model input, so a light model would have to
  find 4-5 px balls on human labels alone. That is the question a training run answers. It is
  proposed below the line, not run.

**Proposed, not run (pre-declared 2026-12-05, gated on Mark):** YOLOX-Tiny (Apache-2.0) trained on
human labels only, on the clean-label training games. It would run on product 560 px tiles at 640
input as the far or coarse model, and B would keep the tiles where it is needed. Its adopt test is
the same instrument as everything else: whole-Spencerport in frame with the gate's selector, by
band, plus hours per game on the Iris Xe and the phone NPUs.

**EXP-DEV-1 check, resolved: the 8.33 s D-FINE cell is wrong.** Re-measured with the same
`device_bench run` and `tile` on the same laptop (OpenVINO GPU), D-FINE-S takes 43.4 ms per tile
inside the frame and 3.23 s per 60-tile frame (median of 4; inference is 83% of the frame).
`tile` alone gives 42.6 ms. The frame time follows from the tile time, as it does for every other
model. B in the same session takes 6.02 s per frame and 83.7 ms per tile (EXP-DEV-1 listed 10.67 s
and 131 ms, measured at fp32 where today's plugin defaults to fp16, as EXP-DEV-4 found). Even
EXP-DEV-1's own 59 ms per tile implies about 4.3 s per frame, so 8.33 s cannot be right. The
D-FINE row of EXP-DEV-1's Result 1 is annotated below its table.

**Added 2026-12-05 (Mark: get much nearer the reference tool's speed), before any whole-game run:
a low-resolution proposal pass.**
- **Speed reference.** A reference broadcast tool runs one detector pass per frame on the whole
  panorama at 1600 px wide. Measured from its own log on the GTX 1060 server, a full 8K Reolink
  game is 6,900.6 s for 114,720 frames: 60 ms per frame, or 1.75 h per 90-minute game at every
  frame. On the Iris Xe laptop only 60 s 8K clips exist: 300-380 ms per frame including startup,
  very roughly 9 h per game. Its far-ball recall is the weak point this project exists to fix.
- **Arm.** B on 1680 px source tiles (5 tiles across the band, about 2,200 px of frame width
  per 512 input) is the cheap whole-frame pass. Its candidates above `conf_p` are proposals. B's
  full-detail 560 tiles then run only where needed: within 3 m of the top `P` proposals, plus
  the tracked windows.
  - `replace_sweeps`: the low-resolution pass plus proposal tiles stand in for every full sweep.
  - `every_frame`: the low-resolution pass runs on every detected frame, and full sweeps run only
    every `p_full` seconds.
- **Grid:** mode {`replace_sweeps`, `every_frame`} x `P` {1, 3, 6} x `conf_p` {0.1, 0.25} x
  `p_full` {10 s, none}, crossed with the same 10-setting tracked shortlist. Same adopt rule,
  in-frame confirmation included.
- **Cost.**
  - The low-resolution pass is costed as 4 tiles. A product layout would cut the 1,579 px band
    into 4 tiles of about 1,790 px in one row; the replay's 5-tile 1680 dump is its accuracy
    stand-in.
  - Iris Xe: the EXP-DEV-4 model with batch-4 rounding on the frame's total tiles.
  - GTX 1060: B's gate chain measured 2.87 s per detected frame for 60 tiles, so 48 ms per tile,
    taken as linear. Its per-frame overhead at small tile counts is not measured, so 1060 hours
    for windowed policies are a lower bound.
  - Hours per game are reported for both devices against the reference tool's 1.75 h on the 1060.
- **Dumps.** The SPC stride-8 window at 1680 is already queued (item 008). The decision on the
  whole game needs B at 1680 over all of Spencerport's active play at stride 4 with the final B:
  about 1.5-2 GPU-h, queued after the gate chains with item 011.

**Addendum, pre-declared 2026-12-05 01:10 before its dump exists: half-resolution sweeps.**
Sweeps run on B at 1120 px tiles (cost 0.25 per 560 px tile), windows on B at 560
(`--sweep-cheap`). This is Mark's "slower and more detailed model only when we need it" applied
to the sweep. Same tracking grid, same adopt rule.

**Preliminary result (SPC stride-8 window, 3-epoch B, 133 GT; decides nothing).** Hours per game
are at stride 8 (13,143 detected frames), because the window was dumped at stride 8.

| setting | tiles per frame | R10 | R15 | far R15 | Iris Xe h | X Elite h | 8 Gen 3 h |
|---|---|---|---|---|---|---|---|
| full frame | 60 | .707 | .789 | .763 | 23-33 | 8.0-9.8 | 7.3 |
| tracked, cheapest within 3 points (conf .25, r0 3 m, v 10 m/s, sweep after 2 s and every 5 s, k 2) | 14.2 | .782 | .835 | .825 | 5.4-7.8 | 1.9-2.3 | 1.7 |
| tracked, 9.8 tiles (k 1, sweep after 1 s) | 9.8 | .586 | .737 | .746 | 3.7-5.4 | | |
| full frame + hn4 on near tiles (>= 12 px, scores x 0.35) | 41.9* | .699 | .789 | .763 | | | |
| tracked + hn4 near tiles | 12.9* | .805 | .865 | .842 | 4.9-7.1* | | |

\* Iris Xe cost units (hn4 at 0.45 of a B tile); hn4 is not measured on NPUs.

- **Tracked tiles cost about a quarter of the tiles at no loss on this window.** The best settings
  score above full frame, because the windows hide distractors from the tracker. That is the top
  of a 256-setting grid on 133 labels, so it is partly selection: the median setting at 10-20
  tiles scores R15 .53-.69. Two hypotheses (k 2) beat one (median R15 .74 against .69).
- **hn4 on near tiles needs score calibration.** Unscaled, its scores (median top-1 .85 against
  B's .47) pull the tracker onto near-field distractors (R15 .789 to .15 at >= 10 px). Scaled by
  0.35 it costs nothing at >= 12 px, but saves only 30% of the Iris Xe cost.
- **Stride.** On this window, stride 16 against stride 8: full frame R15 .774 against .789, R10
  .684 against .707. The cheapest tracked setting within 3 points at stride 16 uses 16.9 tiles.

**Preliminary, part 2 (same window; B at 1120 px tiles dumped 02:11 on 12-05, same 749 frames).**

| setting | tiles per frame | R10 | R15 | far R15 | Iris Xe h (stride 8) |
|---|---|---|---|---|---|
| full frame, B at 560 | 60 | .707 | .789 | .763 | 23-33 |
| full frame, all tiles at 1120 (half resolution) | 15 | .271 | .331 | .342 | |
| B at 1120 on near tiles (>= 12 px), 560 elsewhere | 35.3 | .699 | .789 | .763 | 13-19 |
| tracked, sweeps at 1120 (cheapest at R15 >= .75) | 10.2 | .684 | .759 | .746 | 3.9-5.6 |
| **tracked + B at 1120 on near tiles** (same setting as the tracked-only pick) | **10.2** | **.759** | **.835** | **.833** | **3.9-5.6** |

- **Half resolution only works on near tiles.** On every tile it loses the far balls (far
  ceiling R15 .965 to .640). On tiles where the ball is 12 px or more it costs nothing, and the
  tile count falls to 0.59x on every device, because the cheap model is B itself.
- **Half-resolution sweeps fail.** A sweep is what finds a far ball again, so it needs full detail.
  Median R15 is .13-.16 at 8-16 tiles.
- **Tracking and near-tile routing combine.** The tracked-only pick runs at 10.2 tiles instead of
  14.2 with the same accuracy. Across the grid the medians rise too: R15 .67-.68 at 8-16 tiles,
  against .48-.56 for tracking alone.

**Amendment 2026-12-05 ~23:30: the replay's truth included 82 AutoCam rows.**
- Spencerport's `ball_labels.jsonl` holds 1,312 `src: human` ball rows and 82 `src: autocam`
  ball rows (checked on the server).
- `tile_policy_sim` and `roi_tracking_sim` loaded every ball row as truth. So the window results
  above (in-frame, tracker R*, recall by size) scored some frames against an AutoCam row. Both
  tools now load `src: human` rows only and refuse a game with none.
- The window numbers above are recomputed before they are used. Until then they stay
  "directional only", as already marked.
- The whole-game decision runs have not run yet, so they use only human rows.

**Result:** pending.

---

## EXP-BALL-75 and EXP-BALL-76: meeting the overnight-on-a-laptop requirement at B's accuracy (backlog, pre-declared 2026-12-04)

Both run once B has converged (EXP-BALL-74), against DECISIONS 2026-12-04 (ship requirement:
about 1.1 s per detected frame on an integrated-GPU laptop). One line each until B's numbers are
in:

- **EXP-BALL-75, B windowed:** taken over and extended below. See "EXP-BALL-75: tracked tiles
  and near-tile routing for B" (pre-declared 2026-12-05).
- **EXP-BALL-76, a fast model trained on B's outputs.** B labels many unlabelled games, and a
  heatmap model trains on those labels plus the human labels. EXP-DEV-3 measured that on the
  Iris Xe the cost follows pixels, not architecture. The current model at product settings is 31 h
  per game. A 1552x2560 band strip takes 627 ms and a 776x2560 strip 333 ms. So the model has to
  run on about a quarter of the pixels: a half-resolution band (`target_width` 3840), about 8 h
  full frame and about 4 h windowed. There the ball is about 5-8 px. **Step 1 (cheap, decides
  feasibility):** the current recipe at half resolution, scored on chain 2's instruments by ball
  size. **Then:** adopted only if it meets the speed requirement on the Iris Xe and its gate in-frame
  result is no more than 3 points below B's.
  **Superseded by Mark's clean-provenance rule (2026-12-05):** no model is trained on another
  model's outputs; a fast model is trained on human labels only (hints from a model are allowed
  only when a person confirms them). The original text is kept above for the record.

---

## EXP-MASK-1: how many labelled balls the detection mask hides, and a pre-declared margin A/B (2026-12-04)

**Question.** The detector only sees pixels inside the field mask (the field polygon, with the far
side lifted `FAR_MARGIN_PX` = 400; `BOUNDARY_MARGIN_PX` = 0). A ball on the near touchline or at a
corner sits on the polygon edge. How much recall does that cost, and what causes it?

**Method.** For every human ball label, the signed distance from the ball to the mask, in ball
diameters at that spot (from the field geometry: 2–18 px, median ~5). Eval sets as in the detector
tier: SPC-18k (g 5473–23473), SPC-134 (g 3392–9388), FAIR-6k (g 47640–53640). Training set: the 12
clean-label chain games with human labels. Frames rendered and inspected for the SPC-18k cases.

**Result.**

| set | labelled balls | outside mask | ceiling | ≤0.5 d | ≤1 d | 1–3 d | >3 d |
|---|---|---|---|---|---|---|---|
| SPC-18k | 905 | 41 | 95.5% | 4 | 8 | 21 | 12 |
| SPC-134 | 134 | 1 | 99.3% | 0 | 0 | 0 | 1 |
| FAIR-6k | 175 | 0 | 100% | 0 | 0 | 0 | 0 |
| training games | 2954 | 158 | 94.7% | 24 | 37 | — | 91 |

Training games by edge: near touchline 90 (≤1 d: 21, >3 d: 51), left end line 40, right end line 19,
far side 9 (all >3 d). Every masked ball lies outside the raw polygon. These counts are the games'
existing human labels only. The clean-label review added 512 accepted balls, and the crop builder
skipped 34 of them (6.6%) as outside the mask, against 150 of the 2489 human labels it used.

On the frames, SPC-18k's 41 masked balls are about four events, and one is in play: a corner kick
with the ball on the line at the flag (4 frames, ~0.4% of the labels). The rest are behind the goal
lines (balls being fetched, a ball in the bushes) or at the top edge of the frame. The eval sets
contain no masked near-touchline ball, so they cannot show the touchline case; the training games
can (e.g. a ball on the painted near touchline, half outside the polygon).

**Cause.** The polygon is drawn on the lines: its corners sit on the corner flags, and its edges
follow the goal line and the painted touchline. A ball on a line has its centre on or just past
the edge, so it is half masked. The far-margin lift does not erode anything: lifting the far points
rotates each end-line edge outward, adding a wedge behind the goal line toward the far corner
(~170 px at SPC's right end). Balls fetched there read as only 0–4 diameters outside.

**Margin.** A perspective-scaled margin of 1 ball diameter on the near touchline and end lines
recovers +8 on SPC-18k (ceiling 96.4%) and +37 in the training games. At 2 diameters most of the
additional balls are out of play behind the end lines. The seated near-side crowd at SPC is
~4–5 diameters below the line, judged by eye. EXP-BALL-38 showed that a blanket +250 px margin
lets that crowd fill the candidate list (ball-in-viewport .915 → .600).

**Pre-declared A/B (runs after the clean-label chain, on its winning arm, GPU sequential).**
- control: today's mask.
- M1: +1 ball diameter, perspective-scaled, on the near touchline and both end lines only.
- M1w: M1, plus clipping the lifted far points so the end-line edges do not rotate outward behind
  the goal (removes the wedge).

Instruments: the detector tier on SPC-18k, SPC-134 and FAIR-6k, plus the training-game near-line
count above. **Adopted only if** it is no worse on the SPC-18k and SPC-134 detector metrics
**and** recovers on-line balls. If both variants pass, M1w wins (it removes the wedge). The
winner is implemented.

**M1w is out before any training (2026-12-04, CPU).** `detection_mask_polygon` implements both
variants (commits 238948bf, 762f1432). Counting human-labelled balls outside each mask:

| set | human balls | control | M1 | M1w |
|---|---|---|---|---|
| SPC-18k | 823 | 41 | 33 | 228 |
| SPC-134 | 134 | 1 | 1 | 19 |
| training games | 2489 | 153 | 116 | 467 |

M1 recovers what the counts above predicted (+8, +37). M1w masks 187 more SPC-18k balls than the
control. On the frames they are goal-mouth play at the far goal, about 3.5 ball diameters past the
drawn end line. Lens curvature bends the real goal line outward there, while the outline's end-line
edge is straight. The wedge the far-margin lift adds behind the goal is therefore not only fetched
balls: it is what keeps far goal-mouth play detectable. M1w would cut SPC-18k's ceiling by about 23
points, which fails the pre-declared "no worse" condition, so it is not trained. The far end line
needs a curved (or lens-aware) edge before any clip can work.

**Result of the A/B (control vs M1):** pending. Both stores are built with the gate checkout's code
and trained with arm A's recipe; it runs on the GPU queue after the gate chains.

---

## EXP-DEV-3: does arm B run on a laptop or phone NPU, and which devices meet the overnight requirement (2026-12-04)

**Question:** arm B (RF-DETR Small, 512) takes 2.6 s per 8K frame on the GTX 1060. Does it run on
a modern NPU (Intel Core Ultra, AMD Ryzen AI, Qualcomm Snapdragon X and phones, Apple Neural
Engine), and which device classes meet DECISIONS 2026-12-04 (a 90-minute game in about 8 h)?

**Budget.** 90 min at 19.47 fps is 105,138 frames, or 26,285 detected frames at stride 4. 8 h is
28,800 s, so the budget is **1.10 s per detected frame, all in**. Every frame is decoded (a keyframe
every 40). Software HEVC decode of the 8K smoke clip (`tiny__h1.mp4`, PyAV 19, threads auto) ran at
26.5 fps on the i7-1270P, with another CPU job running. That is about 1.1 h per game, or 0.15 s per
detected frame, and it can run beside GPU or NPU inference. Pre/post is 10–17% of frame time
(EXP-DEV-1). That leaves **about 0.9 s per frame of inference, or about 15 ms per tile at 60 tiles**.

**Model.** B's best EMA checkpoint from chain 2's arm B run (written at 20:07, best at epoch 2, while training was still running at about epoch 4; EXP-BALL-74 had not started), copied from the server,
whose GPU was not used), exported at 512 with `rfdetr` 1.12.1 the way `device_bench export` does:
`RFDETRSmall(resolution=512, pretrain_weights=..., num_classes=1).export(shape=(512, 512))`.
The model has opset 17, 1,537 nodes and 28.5M parameters: 121 MB in fp32, 31 MB in int8. It is a
ViT-S backbone plus 3 decoder layers. The deformable attention exports as 3 standard `GridSample`
nodes (4-D, bilinear, zeros padding, `align_corners=0`, one 32x32 level), not as a custom
multi-scale op. Other ops to watch: `TopK` (300 of 1024), `GatherElements`, `Erf`,
`LayerNormalization`, `Sin`/`Cos`. Shapes after the TopK are left symbolic by ONNX shape
inference.

**Result 1: op support per NPU stack.**

| stack | B runs? | evidence |
|---|---|---|
| Intel NPU (OpenVINO, Core Ultra) | **yes, whole graph** | Measured: OpenVINO 2026.5 compiled the whole graph offline into one NPU blob with its built-in compiler, `compile_model(m, "NPU", {"NPU_PLATFORM": "NPU3720" or "NPU4000", "NPU_COMPILER_TYPE": "PLUGIN"})`. Meteor Lake and Lunar Lake: fp16, 25 s, 90 / 102 MB, 450 MB RSS, the runtime model is one NPU subgraph. Speed is not measured (no Core Ultra machine) |
| Qualcomm Hexagon (QNN, Snapdragon X and phones) | **yes, published for this model** | https://huggingface.co/qualcomm/RF-DETR: RF-DETR-small, 512x512, 28.5M params, compute unit NPU (Result 3). The ONNX Runtime QNN EP table (https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html) lists `GridSample` and `TopK` but not `GatherElements` or `Erf`, which would run on the CPU through ORT |
| AMD XDNA (Ryzen AI, Vitis AI EP) | **partly, from the docs; not measured** | https://ryzenai.docs.amd.com/en/latest/ops_support.html: `GridSample` is BF16 only, `LayerNormalization` is XINT8 only, so no one precision covers the graph. https://ryzenai.docs.amd.com/en/latest/modelrun.html: "The remaining subgraph(s) are executed on the CPU." |
| Apple Neural Engine (Core ML) | **unknown** | https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html: `GridSample` supported (MLProgram, 4-D, linear/zeros); `TopK` and `GatherElements` not listed. Apple documents nothing on `resample` on the ANE; https://developer.apple.com/forums/thread/741232 reports it on the CPU. Settling it needs Xcode's performance report on a Mac |
| DirectML on an NPU | **no path** | https://learn.microsoft.com/en-us/windows/ai/directml/dml: "DirectML is in sustained engineering". Its NPU support stayed an Intel-only developer preview. Windows ML reaches NPUs through the OpenVINO, VitisAI and QNN providers (https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers), so the rows above apply |

Qualcomm also publishes Deformable DETR (multi-scale deformable attention, 480 px) at 2,795 ms on the
X Elite (https://huggingface.co/qualcomm/DeformableDETR). B's single-level `GridSample` form is the
cheap one: 32–39 ms per tile.

**Result 2: int8.** NNCF 3.5 post-training quantization (`nncf.quantize(..., model_type=TRANSFORMER)`)
on 300 of B's own validation tiles (`tiles_link/valid`, odd image ids), scored on 400 other
validation tiles (even ids, all with a ball). Each 560 px tile is resized to 512, run on OpenVINO
CPU, and counted a hit when a candidate is within 10 px of the label centre:

| threshold | fp32 top-1 / top-5 | int8 top-1 / top-5 |
|---|---|---|
| 0.05 (product floor) | **0.532 / 0.682** | **0.525 / 0.677** |
| 0.3 | 0.453 top-1 | 0.427 top-1 |
| 0.5 | 0.287 top-1 | 0.195 top-1 |

int8 costs 0.7 points at the product floor. Scores shrink (median top-1 difference 0.034, p90
0.072), so any threshold above the floor would need re-tuning. int8 is **2.3x faster on the CPU**
(4 threads: 127 against 296 ms per tile). The OpenVINO **GPU plugin fails to compile the int8
model** (`ConvertWeightCompressedConv1x1ToMatmul`), so int8 does not help on the Iris Xe today.
This is B mid-training, so the absolute recall is not B's final level; the fp32 against int8 gap is the
quantity.

**Result 3: hours per 90-minute game** for B, full frame (60 tiles) and windowed (EXP-DEV-1 K=6,
0.42x tiles, about −8 points R15 measured on hn4's scores). Computed as tiles x ms per tile x 1.15
x 26,285 frames. The Iris Xe and CPU per-tile times are measured; the Snapdragon times are Qualcomm's
published per-inference figures (huggingface.co/qualcomm/RF-DETR).

| device | B ms per tile | full | windowed | meets 8 h? |
|---|---|---|---|---|
| Iris Xe (i7-1270P), OpenVINO GPU | 91 (today, random input) – 131 (EXP-DEV-1) | 51–78 h | 22–33 h | no. Stride 8 on top: about 11–16 h |
| i7-1270P CPU, int8, 4 threads | 127–138 | about 60 h | about 26 h | no |
| Snapdragon X Elite NPU | 32 (w8a16) – 39 (fp) | 17–20 h | 8–9 h | borderline, windowed only |
| Snapdragon X2 Elite NPU | 15 (w8a16) – 19 (fp) | 9–10 h | 4–5 h | yes |
| Snapdragon 8 Elite / 8 Elite Gen 5 phones (2025) | 15–21 | 8–11 h | 4–5 h | yes |
| Snapdragon 8 Gen 3 phones (2024) | 29 (fp) | about 15 h | about 7 h | windowed only |
| Core Ultra NPU | compiles, not measured | | | |
| Snapdragon 8 Gen 2 (S23), Pixel 8 (Tensor, no QNN), iPhone 15, iPad | not measured | | | |

Also not measured: phone hardware decode of 8K HEVC at 19.47 fps, and thermal throttling over 8 h.

**Result 4: the other levers, measured on the Iris Xe (OpenVINO GPU, median of 10 after 3 warm-up
runs, random input).**
- **RF-DETR Nano is not a lever.** It has the same ViT-S backbone and a 114 MB ONNX, and runs at
  48 ms per tile at its 384 input. Covering the field band at native resolution takes about 128
  tiles of 384, which is no cheaper than Small's 60 tiles (CPU: 161 ms per tile).
- **On an integrated-GPU laptop, pixels per frame matter more than architecture.** hn4 at product
  settings is already 31 h per game on the Iris Xe (EXP-DEV-1: 20.6 h per video hour). Its cost
  scales with pixels: a 1552x2560 strip takes 627 ms, a 776x2560 strip 333 ms. A heatmap model at
  hn4 size meets the budget on the Iris Xe only on about a quarter of the pixels (a half-resolution
  band): about 8 h full frame, about 4 h windowed. At half resolution the ball is about 5–8 px; how
  well a model finds it there is not tested.

**Conclusions:**
1. **B fits a modern NPU.** It compiles whole for the Intel NPU and runs on the Qualcomm NPU at
   about GTX 1060 speed (X Elite) or 2x it (X2 Elite, 2025 phone chips). AMD runs part of it on the
   CPU; Apple's Neural Engine is unknown.
2. **B meets the overnight requirement only on 2025+ Snapdragon chips, or on an X Elite with
   windowing.** It does not meet it on an integrated-GPU laptop (Iris Xe) in any setting measured.
3. **For EXP-BALL-76:** a fast model trained on B's outputs meets the budget on the Iris Xe only
   with reduced-resolution input (about a quarter of the pixels, a half-resolution band), not only
   at hn4 size. Its accuracy has to be checked on 5–8 px balls.
   **Superseded by Mark's clean-provenance rule (2026-12-05):** no model is trained on another
   model's outputs; a fast model is trained on human labels only (hints from a model are allowed
   only when a person confirms them). The original text is kept above for the record.
4. **For EXP-BALL-75:** windowing is what brings the X Elite inside the budget. Re-run the sweep on
   B's own full-frame candidates, since B's top-1 may be more reliable than hn4's.
5. **int8 is nearly free** (−0.7 points at the floor, 2.3x on the CPU, about 20% on the Qualcomm
   NPU). On the Iris Xe it is blocked by the OpenVINO GPU compile error.

---

## EXP-DEV-1: what the ball-detector candidates cost on real user hardware, and what windowed (scan + track) detection buys (2026-12-04)

**Question:** inference runs on the camera manager's own machine. How long does each
architecture from the clean-labels bake-off take per hour of video on a desktop GPU, a laptop
with integrated graphics and an Android phone? Can a cheaper pipeline, with full-frame scans
only occasionally and windows around the tracked ball in between, close the gap, and what
does it cost in accuracy?

**Models (ONNX, fp32; pretrained weights, since speed does not depend on training):** hn4
heatmap (`hm_reolink_hn4/best.pt`, gray3, 4.3 MB); D-FINE small (COCO, 640 px input,
41.9 MB); RF-DETR Small (512 px, its native and only exportable size, 122 MB); RF-DETR Base
(560 px, 115 MB). D-FINE needed its encoder's float64 sine position embedding baked in as a
constant: onnxruntime has no double `Cos` kernel. RF-DETR Small refuses export at 560 (patch
16 x 2 windows needs a multiple of 32), so arm B now trains at 512 (a6ffa46).

**Workload:** one 7680x2160 Reolink frame from the Spencerport eval game. Heatmap: the
product `HeatmapDetector` (iso dewarp band 1552x7680, 3-frame stack, `infer_band` 2560/256
gives 4 band tiles, peaks). Box arms: `field_band_rect` tiled at 560/64 overlap, which gives
**60 tiles per frame**, then RGB, normalise and top-k decode. Times are end to end per frame
with decode excluded. **Production rate:** the footage runs at 19.47 fps (game.json segments,
5,840 frames per 5 min) and `ball_detect` runs at `detect_frame_interval = 4`, so
**17,523 detected frames per hour of video**. Every frame is still decoded, and the heatmap
also dewarps every frame. That decode cost is not in these numbers.

**Tools:** `training/cli/device_bench.py` (export, `run` full frame, `tile` per tile) and
`training/tools/ort_bench_android/ort_bench.cpp` (NDK binary on the ORT 1.32 Android AAR:
CPU, XNNPACK, NNAPI, WebGPU).

**Result 1: full frame, best execution provider per device.** Each cell gives seconds per 8K
frame and **compute hours per hour of video** at stride 4.

| device / EP | hn4 heatmap | D-FINE-S | RF-DETR-S | RF-DETR-B |
|---|---|---|---|---|
| GTX 1060 6 GB, ORT CUDA | 1.14 s / **5.5 h** | 1.88 / **9.2 h** | 2.60 / **12.7 h** | 3.32 / **16.2 h** |
| Iris Xe (i7-1270P), OpenVINO GPU | 4.24 / **20.6 h** | 8.33 / **40.5 h** | 10.67 / **51.9 h** | 16.66 / **81.1 h** |
| Iris Xe, ORT DirectML | 7.67* / 37 h | 9.27 / 45 h | 11.81 / 57 h | 16.42 / 80 h |
| i7-1270P CPU, 4 threads (OV/ORT) | ~19 / ~94 h | 28.0 / 136 h | ~45 / ~218 h | ~83 / ~406 h |
| Pixel 5a (SD 765G), ORT CPU 4 thr | ~49 / ~237 h | ~48 / ~235 h | ~89 / ~432 h | ~163 / ~792 h |
| Pixel 9 | not yet measured | | | |

**Amended 2026-12-05:** the Iris Xe OpenVINO D-FINE-S cell (8.33 s / 40.5 h) is wrong. A
re-measure with the same tool on the same laptop gives 3.23 s per frame (43 ms per tile, fp16;
EXP-BALL-75, measurement (ii)). Its own 59 ms per tile implied about 4.3 s.

\* DirectML heatmap was run at 1024-wide band tiles (10 per frame) to stay inside the laptop's
memory limit. `~` marks an estimate: measured per-tile time x tiles / the measured
inference share. The phone row is inference only.

Per tile (ms): 1060 CUDA heatmap 2560 strip 273, D-FINE 26, RF-DETR-S 36, RF-DETR-B 47. Iris
Xe OV-GPU heatmap 1024 strip 498, D-FINE 59, RF-DETR-S 131, RF-DETR-B 170. Pixel 5a CPU:
heatmap 1024 strip 5,890, D-FINE 805, RF-DETR-S 1,481, RF-DETR-B 2,713. On the 5a, NNAPI
(fp32 or fp16) and XNNPACK were slower than plain CPU for every model. WebGPU was slower too
for the box models, and lost the device on the heatmap.

**Peak host memory:** heatmap at the product 2560 tile is 5.3 GB on CPU EP and 2.6 GB on
OpenVINO GPU, a real problem for 8 GB laptops; box models use 0.4–0.8 GB. On the phone it is
1.4 GB for the heatmap 1024 strip and 0.3–0.6 GB for box models.

**Pre/post** is 10–17% of the frame time (8K colour convert, crops, normalisation) on every
device.

**Result 2: windowed detection, accuracy.** `training/cli/roi_tracking_sim.py` replays a causal
policy over full-frame hn4 stride-4 candidate dumps. Both detector families are local, so a
window yields the full-frame candidates inside it, up to heatmap border effects (16 px edge
dropped). It then scores the production `track_ball` against human GT in meters, using
`eval_detector`'s gates and bands. Policy: scan the full frame every `rescan` sampled frames
or when every track is lost. Otherwise run K windows (W x W source px) around
constant-velocity predictions, seed tracks from the strongest scan candidates not already
covered, and drop a track after 2 misses. **Games:** the 4 with existing full-game hn4 dumps
and human GT (Pittsford 05-07, Chili 05-27, Fairport 05-30, Lakefront 06-07; 2,064 GT pooled).
**These are hn4 training games**, so absolute levels are flattered. The full-vs-smart *drop*
is the paired quantity. SPC-18k and IRON-18k have no hn4 full-frame dump (one 18k-window
re-dump is about 1.5 GPU-hours).

| policy (W px, rescan, K) | box tiles/frame (x full) | track R5 | track R15 | far R15 | cand. ceiling R15 |
|---|---|---|---|---|---|
| **full frame** | 60 (1.00) | **0.403** | **0.509** | **0.508** | 0.883 |
| 1120, every 10 (0.5 s), K=12 | 32 (0.53) | 0.373 | 0.469 | 0.483 | 0.842 |
| 1120, every 5, K=6 | 30 (0.50) | 0.347 | 0.434 | 0.454 | 0.833 |
| 1680, every 10, K=6 | 49 (0.82) | 0.355 | 0.443 | 0.446 | 0.830 |
| 1120, every 10, K=6 | 25 (0.42) | 0.338 | 0.430 | 0.448 | 0.812 |
| 1120, every 20, K=6 | 21 (0.36) | 0.317 | 0.403 | 0.422 | 0.778 |
| 1120, every 40, K=6 | 18 (0.29) | 0.281 | 0.360 | 0.379 | 0.728 |
| 560, every 10, K=6 | 10.5 (0.18) | 0.278 | 0.367 | 0.374 | 0.742 |
| 1120, every 10, K=3 | 16 (0.27) | 0.246 | 0.321 | 0.342 | 0.705 |
| 1120, every 10, K=1 | 10 (0.17) | 0.178 | 0.261 | 0.280 | 0.379 |

The trade-off is smooth and steep: every halving of compute costs about 4–8 points of R15.
Single-window tracking (K=1) halves accuracy, because hn4's top-1 score often picks a
distractor between rescans. Rescanning on *any* lost track (Fairport, K=6) pushed scans to
21% of frames for no gain over "only when all are lost". On the heatmap, windows save less
than on box arms: a 1152² crop costs 92 ms on the 1060, a third of a 2560-wide strip, so
K=6 of them is about 0.5x the full frame.

**Result 3: time per hour of video, full frame vs windowed** (K=6, 1120 px, rescan 0.5 s; the
K=12 setting gives about 1.25x these numbers):

| device | heatmap full → windowed | D-FINE-S full → windowed | RF-DETR-S full → windowed |
|---|---|---|---|
| GTX 1060 | 5.5 h → ~2.7 h | 9.2 h → ~3.8 h | 12.7 h → ~5.3 h |
| Iris Xe (OV-GPU) | 20.6 h → ~10.4 h | 40.5 h → ~17 h | 51.9 h → ~22 h |
| Pixel 5a CPU | ~237 h → ~138 h | ~235 h → ~99 h | ~432 h → ~182 h |

**Conclusions:**
1. **Nothing is real time.** That needs at most 0.21 s per 8K frame at stride 4; the best is
   1.14 s (heatmap on a 1060).
2. **Only a discrete NVIDIA GPU makes a game an overnight job:** heatmap on a 1060 is about
   8 h per 90-minute game.
3. **Laptop iGPUs are multi-day per game** (heatmap about 31 h per 90 min).
4. **Phones are not viable** for full-game detection with any candidate: more than 1 week of
   compute per game on a 5a.
5. **The heatmap is the cheapest candidate on every device** except the phone, where it ties
   D-FINE. Its 13 MP band is fewer pixels than the box arms' 60 tiles (19 MP of source).
6. **Box arms rank by cost D-FINE-S < RF-DETR-S < RF-DETR-B on every device.**
7. **Windowed detection buys about 2x for about 8 points of R15 at the hn4 score quality.**
   It does not change any device's class: the laptop iGPU goes from multi-day to about
   10 h per video hour.
8. **Not recommended now.** The bigger levers are fewer pixels per frame (a lower-resolution
   or decimated band) and a detector whose top-1 is reliable, which is what makes narrow
   windows safe.
9. **Revisit windowed detection** if a bake-off arm's score ordering is much better than
   hn4's: re-run the sweep on that arm's full-frame dump.

**Runtime hazards found:**
1. `onnxruntime-gpu` 1.32's `[cuda,cudnn]` extras pull CUDA 13, which has no Pascal support.
2. cuDNN 9.29 fails to initialise on the 1060.
3. Both are silent: ORT logs an "EP_FAIL ... falling back to CPU" warning and retries the
   whole session on CPU, so the provider list still reads CUDA.
4. The working combination was ORT 1.24.4 + CUDA 12.9 + cuDNN 9.5.1.
5. `device_bench` now hard-fails on such a fallback. The product's `create_session` only logs the
   providers at load, before any run, so it would not catch this.

---

## EXP-ENC-15: how high the recorder can go, and for how long — 35 Mbps is the default; no rate was free of missing frames (2026-11-29)

**Question:** EXP-ENC-14 recorded two minutes at 30 Mbps. What is the highest rate the camera can
record at for the length of a game, with the one-minute rollover running, and lose no frames?

**Setup:** build 4928 for the measurements, build 4931 at the end. Rate set with `setevbr` as in
EXP-ENC-14, with the minimum and "still" QP at 8 so that the still room demanded the full rate.
Each finished file was read from the card over HTTP and its video timing table (`stts`) parsed: a
frame is counted **missing** where a sample lasts 100 ms instead of 50. Kernel `size not enough`
messages were counted throughout and were zero in every run below.

**Result 1 — two-minute recordings, no rollover (override helper):**

| asked | recorded | missing frames |
|---|---|---|
| 30 Mbps | 30.03 | 0 |
| 35 | 35.03 | 0 |
| 40 | 40.01 | 0 |
| 45 | 45.01 | 0 (run twice) |
| 47.5 | | 2 |
| 50 | | 1 (run twice) |
| 60 | 59.93 | some (100 ms gaps) |

So the frame loss EXP-ENC-14 saw at 40 and 50 Mbps was in the live-view path, not the encoder or
the recorder: the same rates record. 45 was taken as the ceiling to test for longer.

**Result 2 — 88 minutes with rollover.** The camera was made to record through its own recording
daemon, as at a field (a router address that does not exist put in `home_macs.txt`, so the daemon
decided it was away), rolling a segment every 60 s. 84 segments, 86.8 minutes of video, 23.5 GB.
The rate was changed during the run. Counted by the rate each segment was actually recorded at:

| rate | segments | minutes | frames | missing | per minute |
|---|---|---|---|---|---|
| 45 Mbps | 22 | 23.9 | 28,725 | 9, in 8 segments | 0.38 |
| 40 | 8 | 8.1 | 9,746 | 5, in 4 segments | 0.62 |
| 35 | 34 | 34.5 | 41,397 | 2, in 2 segments | 0.06 |
| 30 | 8 | 8.1 | 9,774 | 0 | 0 |
| 20.97 (same command) | 6 | 6.0 | about 7,250 | 0 | 0 |

Every missing frame was a single one, in the middle of a segment (frame 500 to 1100 of about 1200),
never at a rollover. Rollovers did not reset the rate control. Two rollovers did not split (two
segments of about two minutes). Six more segments span a change of rate or the reset below: four
had no missing frame, one (the last at 20.97, during which the rate was changed) had 2, and one is
the reset. The segment straight after the change from 20.97 to 30 recorded 10.2 Mbps and the next
30.2; not explained.

**Result 3 — the camera's application put its own rate back once, by itself.** At 65.8 minutes
the rate-control row read the stock values again. The segment that covers it lost 19 frames
(about a second) and recorded at 11.9 Mbps until the rate was set again. The last lines of the
kernel log were the sensor interface being switched off and on and the exposure settling, which is
what a day/night switch looks like, and it was dusk; the log has no timestamps, so that is not
established. Whatever the cause, it answers the question EXP-ENC-14 left open: the rate has to be
watched and set again, not set once.

**Result 4 — missing frames are not peculiar to the higher rates.** Recordings already on the
card from 2026-08-22, made at the camera's own rate control on a quiet scene (1.2 Mbps): 4 single
missing frames in 15 minutes (0.27 a minute). Two one-minute recordings at 35 Mbps on build 4931
at the end of the day: one with none missing, one with 3 (at 14.5 s, 42.8 s and 60.4 s). All the
35 Mbps recordings of the day together: 5 missing in 38.5 minutes (0.13 a minute); 40 and 45
together: 14 in 38 minutes (0.37). **No rate tested, the camera's own included, recorded for long
with no frame missing.** What can be said is that at 30 and 35 the loss is no higher than in that
one sample at the camera's own rate, and at 40 and 45 it is about three times higher than at 35.
One more file from 2026-08-22 is a warning about all of these numbers: two minutes at 20.7 Mbps,
the camera's own rate control at its cap (scene not known), with 26 frames missing, 19.8 fps
overall. That is twenty times worse than anything measured here on a still room, so the still-room
figures may not carry over to a scene that really fills the rate. The rates were run one
after another, not interleaved, so a cause that came and went with the time of day is not ruled
out. What drops the frame is not known: the kernel logs nothing.

**Result 5 — a defect in the recording daemon, found on the way.** After the daemon deleted a
recording made at home it also removed that day's folder (`rmdir`). The camera's recorder does not
create the folder again: with recording switched on it then wrote nothing, with no error anywhere,
until the folder existed again or the camera rebooted. A camera that starts cold at a field is not
affected (the recorder makes the folder at its first recording after boot); one that was at home
and is then carried, powered, to a field on the same day would have recorded nothing.

**What was built from this (build 4931):**
- `S39_Bitrate`: 35 Mbps while the recording daemon says the camera is recording, the camera's
  own rate otherwise; settable 21 to 45 with a file on the card. It checks every 20 s and sets
  the rate again if the application has put its own back (Result 3).
- `S99_NetState`: the day's folder is left in place (Result 5), and `home_macs.txt` now adds to
  the routers baked into the build instead of replacing them.

**Checked on the camera:**
- `S39_Bitrate`, run from `/tmp` on build 4928 through a real recording started by the daemon:
  untouched at home; 35 Mbps in the encoder 12 s after recording started; set again 20 s after
  the application was made to reset it (`SetEnc`); a new rate in the file applied in 20 s; the
  application's rate back 4 s after recording stopped. **The first two runs failed and showed two
  faults the offline test had passed**: the kernel's table has stray carriage returns in front of
  the row for the main stream, so the script could not read it at all; and the table shows the old
  rate for up to 0.15 s after a write, so an immediate read-back reported a failure that was not
  one. Both are fixed, and the test's model of the table now reproduces both.
- Build 4931 after the flash: the installed script has the md5 of the source and is running; at
  home the encoder is at the stock values and nothing is recorded. The installed script, run as a
  second copy against a stand-in for the daemon's log, took the real encoder to 35 Mbps, then to
  30 with a quantiser floor of 22 from a file, then back.
- `home_macs.txt` holding only an address that is not this network's: the camera stayed home and
  did not record for 100 s (on 4928 the same file started a recording within 30 s).
- Two 45-second recordings one after the other with a home clean-up between them and no reboot:
  both wrote a file, and the day's folder was still there, empty, after each clean-up.
- A one-minute recording at 35 Mbps made on 4931: 34.95 Mbps, 1220 frames, decodes in ffmpeg
  with no error (H.265 Main, level 5.0 as declared).

**Limits, all real:**
- Still a still room forced to demand bits. On a game the encoder sits at QP 34 to 35 at the
  stock cap; with `min_qp` at its default of 25 the rate at home is 1 to 2 Mbps, so nothing here
  shows what `S39_Bitrate`'s exact command (floor 25, still QP 32) delivers on a pitch, only that
  the encoder accepts it. Whether 35 Mbps improves the far side of a pitch is not measured.
- Recording through the daemon cannot be started at home on 4931 (that is the point of the
  `home_macs.txt` change), so on 4931 the installed script was driven by a stand-in signal, and by
  the real daemon only as the same file on 4928.
- Frame loss: small counts. 2 in 34.5 minutes and 3 in 1 minute are both 35 Mbps.
- The stream declares H.265 level 5.0, Main tier, whose bitrate limit is 25 Mbps. Above that the
  file is outside what it declares. ffmpeg decodes it; no other player was tried.
- The live view loses frames above about 35 Mbps (EXP-ENC-14) while the recording does not.
- At 35 Mbps an hour is 15.8 GB against 9.4 at the stock limit.

**Camera left:** build 4931, at home, not recording, rate control at the application's values
(verified), no override flag, no `home_macs.txt`, every test clip removed by the recording daemon.

## EXP-ENC-14: the main stream above the 20.97 Mbps cap — clean to 35 Mbps, the recorder keeps up at 30, the QP floor moves (2026-11-29)

**Hypothesis:** the 20.97 Mbps ceiling is enforced only in the camera's app (EXP-ENC-06), so the
kernel's own rate-control command can run the main stream above it, at a chosen rate, with nothing
dropped, and the recorder will write it.

**Setup:** build 4928, nothing flashed for this. `setevbr` through `/proc/hdal/venc/cmd`, with
`FrameRate=20000` (thousandths) and the byte rate varied:
`vdoenc setevbr 0 1 0 <ByteRate> 20000 40 20 35 <MinQP> 51 35 <MinQP> 51 0 10 -2 50 30 <StillQP> <StillQP> <StillQP>`.
The television was off, so the scene was the still room, which needs 2.7 Mbps at the stock
settings. Demand was forced instead by lowering the minimum and "still" QP from 25 and 32 to 8
(to 4 for the last run), so that at every rate asked the byte rate, not the QP floor, was the
limit. Each run: write the command, wait 12 s, copy 120 s of the live main stream over RTSP
(`verify/stream_quality.py`), count packets, read slice QPs, count `size not enough` in `dmesg`.

**Result 1 — the rate asked is the rate delivered, up to 35 Mbps:**

| asked | delivered | frames in 120 s | longest gap | gaps over 150 ms | mean P QP | kernel drop messages |
|---|---|---|---|---|---|---|
| stock rate control | 2.73 Mbps | 2401 | 84 ms | 0 | 28 | 0 |
| 20.97 Mbps | 20.97 | 2400 | 131 ms | 0 | 17.8 | 0 |
| 26.21 Mbps | 26.21 | 2400 | 133 ms | 0 | 16.5 | 0 |
| 30.00 Mbps | 29.99 | 2399 | 151 ms | 1 | 15.7 | 0 |
| 35.00 Mbps | 34.99 | 2400 | 170 ms | 6 | 15.2 | 0 |
| 40.00 Mbps | 39.90 | 2394 | 197 ms | 43 | 14.2 | 0 |
| 50.00 Mbps | 33.88 | 1601 (13.3 fps) | 2084 ms | 95 | 12.7 | 0 |

Up to 35 Mbps every frame arrives. At 40 six frames in 2400 are missing and delivery is uneven;
at 50 a third of the frames are gone and keyframes arrive irregularly. The kernel logged no
`size not enough, drop frame` at any rate, so the losses at 40 and 50 are not the output ring
overflowing as EXP-ENC-06 expected, or not logged as that. Where they happen (the streaming server,
the 100 Mbit link, the CPU) was not found. This is the live-stream path; the recorder was tried
at 30 only.

**Result 2 — the QP floor moves.** With `MinQP` 8 the stream ran at QP 13 to 18, against a stock
floor of 25. The table in `/proc/vencrc/info` shows the new limits (`8/35/51`).

**Result 3 — the recorder keeps up at 30 Mbps.** With the rate at 30 Mbps the camera was made to
record at home for two minutes (the override helper in `camsh.py`, then `SetRecV20`). The file grew
by 75 MB every 20 s. The finished main-stream file: 455.7 MB, **30.03 Mbps, 20.00 fps, 2422 frames
in 121.1 s, longest gap 51 ms, a keyframe every 40 frames, audio present, decodes without an
error.** Starting and stopping the recording did not touch the rate control: the row in
`/proc/vencrc/info` read the same before, during and after. No kernel drop messages.

**Result 4 — what the command leaves changed, and how to undo it.** After a `setevbr` write the
rate-control row differs from the app's in more than the fields the command names: the mode reads
`EVBR(m)` instead of `EVBR(s)`, the still-QP offset `(-4)` becomes `(0)`, `bt` goes from 2 to 0 and
the maximum frame size from 3145728 to 0. None of that caused anything visible in these runs.
Undo, as in EXP-ENC-09: `SetEnc` with `bitRate=10240`, then `bitRate=20480`; the row then read
`EVBR(s) … 41943040 25/35/51 25/35/51 … 32/32/32(-4) … 2 3145728`, the app's own values.

**Conclusion:** the hypothesis holds to 35 Mbps on the live stream and to 30 Mbps through the
recorder. More bitrate is available with no patch to the camera's app: a root-filesystem script
that issues this command when recording starts (and re-issues it when the app rebuilds the encode
path) would do it. The app patch that raises the provisioned rate (lever 4, route 2 in
`FAR_FIELD_BITS.md`) is not needed to get there. At 30 Mbps a recording takes 13.5 GB an hour
against 9.4 today.

**Limits, all real:**
- The scene was a still room forced to demand bits with a QP floor of 8. A game does not look
  like that: there the stream sits at QP 34 to 35 at the cap, and what 30 Mbps does to the far side
  of a pitch was not measured. The rule of thumb (bitrate doubles per 6 QP) says about 3 QP.
- Two minutes per rate, one recording of two minutes. Nothing here shows an hour.
- The recorder was tried at 30 Mbps only; whether it keeps up at 35 is not known.
- The camera did not roll segments during the recording (the recording daemon yields while the
  override is held), so rollover at the higher rate is untested.
- Whether the app re-applies its own rate control during a game (a day/night switch, a stream
  reconfiguration) is not known; the ROI daemon had to re-apply every five minutes for that reason.
- No picture comparison: the television was off.

**Camera left:** rate control back to the app's values and verified, recording off, the override
released, and the two test clips removed by the camera's own recording daemon when it resumed.

## EXP-ENC-13: telling a pitch from a blank scene — the outline must follow the picture; the colour rule was refusing real pitches (2026-11-28)

**Why:** EXP-ENC-12 left the detector accepting any still scene of one colour (a dark web page on
the camera; flat green and sky in a port of the code), which is why the game-start hook stayed off.
The two fixes on the table were "require a stronger colour" and "look again after installing".

**Hypothesis:** an outline the network reads off the picture moves when the picture is moved; an
outline it produces out of habit, for a frame with nothing in it, does not.

**Method:** three frames (10 %, 50 % and 90 % of the way through) from each of the 24 Reolink games
of 2026 on the NAS, all 7680×2160, saved as JPEG: 72 frames, 23 outdoor grounds and the blue dome.
Negatives: flat green, sky-blue and navy frames, a sky gradient with noise, three of the camera's
own snapshots of the room, and two of the camera looking at a television showing a pitch. Each
through `fieldroi`; then again with the 768×384 network input moved down 32 rows (180 frame rows,
top row repeated) and the far line's movement divided by 32 ("follow").

**Result 1 — follow separates them, with a thin margin at one ground:**

| | follow |
|---|---|
| 69 frames from 23 games | 0.78 – 1.59 (median 1.08) |
| 3 frames from the 2026-06-08 game at Hilton (turf stadium, the pitch crossed by football lines and numbers) | 0.53, 0.60, 0.65 |
| television showing a pitch, across a room | 0.17, 0.38 (offline); 0.34, 0.34, 0.39 (on the camera, below) |
| the room, television dark or showing a web page | 0.09, 0.12, 0.21 (offline); 0.00–0.07 and 0.34, 0.38 (on the camera) |
| flat green, sky-blue, navy; sky gradient | 0.00 |

Moving the input 64 rows instead separates worse (the dome falls to 0.56–0.62). The near line does
not follow where the pitch runs to the bottom of the frame (down to −0.35), so only the far line is
asked.

**Result 2 — a stronger colour line would have been wrong, and the existing one already was.** The
colour at the middle of the claimed field has a channel spread as low as 8 on real pitches. The
five-game sample behind "measured fields' spread 46 to 118" (EXP-ENC-12) was not representative.
The rule then in force (spread ≥ 24, "the middle must be a colour") refused 4 of the 72 real
frames: all three from the Hilton turf (R 124 G 124 B 113 in full sun: bleached artificial turf is
grey) and one of grass under a low sun with lens flare (R 109 G 116 B 95). At that ground the
detector would never have said yes.

**Result 3 — with the follow check in and the colour requirement out:** 72 of 72 game frames
accepted, 10 of 10 negatives refused (9 by the follow check, the noise frame by its keypoints).
Lowest share of the claimed field matching its own middle: 0.72 (the dome; the line is 0.60).
Run with the real binary, not a port.

**Result 4 — the detector's answer drifts over a game.** Between the three frames of one game the
far or near edge moved by more than 96 rows in 2 of 24 games (near edge by 240 rows in one, far
edge by 98 in another), and by 59–83 rows in five more. Whether the camera was touched or the
detector drifted with the light is not known. Across the 72 frames the far edge is at rows 124–567
and the near edge at 1293–2022.

**Changes made:**
- `fieldroi`: a third check, "the outline follows the picture" (`MIN_FOLLOW 0.45`, midway between
  0.38 and 0.53), run only on frames that passed the others, so an accepted frame now costs two
  passes of the network. The "must be a colour" requirement is removed; "60 % of the claimed field
  is the colour of its own middle" and "not too dark" stay. A pitch in black and white is now
  accepted, in the same place.
- `S38_FieldRoi`: it keeps looking while the recording runs — 180 s after bands go in, then every
  `relook_secs` (900). Field where the bands are: nothing changes. Field elsewhere: the old bands
  stay until one more look agrees, then are replaced in one step (Result 4 is why they stay). A
  look that tells nothing: once is ignored, twice running takes the bands off and starts over.
  With no bands it tries again every 300 s. It also refuses to run a detector whose files do not
  match the checksums beside them, and kills one that has not answered in 600 s.

**On the camera (build 4926, flashed the same evening):** the new binary on the card gives the PC's
answers: a Lakefront frame, rows 191..1417, follow 1.13; a Hilton turf frame, follow 0.53, in
158 s at `nice 19` with 92 MB still available (two passes of the network; a frame refused by an
earlier check stops after one, about 80 s).
The hook, switched on and triggered by hand, was looking at the television showing a dark navy web
page — the scene 4925 installed bands for in EXP-ENC-12. Five looks, three minutes apart, each
refused by the follow check (0.00, 0.05, 0.07, 0.05, 0.03); encoder left at stock after 14 min
45 s. A second session: three looks with the Lakefront clip fullscreen on the same television
(4925: bands in 166 s) were refused at 0.34, 0.34 and 0.39, and then, the clip stopped, two more
looks at the web page were refused at 0.38 and 0.34. So both of yesterday's false accepts are
refused on the hardware, **but the same web page scored 0.00–0.07 in one session and 0.34–0.38
in the next** (the page sat a little differently on the screen), and the highest non-pitch seen
is now 0.39, on the camera, against a line of 0.45 and a weakest real pitch of 0.53. What did
not run on hardware is the hook saying yes: at home nothing the camera sees is accepted now.

**Limits:** the negatives are few and none is an outdoor scene that is neither blank nor a pitch (a
car park, a hillside, the camera lying in the grass looking along it); the margin on either side of
0.45 is under 0.1 (0.06 below, 0.08 above), and one scene moved by 0.3 between sessions, so a
single look near the line means little — the hook's two agreeing looks and its re-looks are what
it rests on, and a wider margin (a second shift, or several averaged) is the obvious next thing
to try; the frames are decoded from recordings, not the camera's own snapshots; one
model, one camera. The threshold was chosen on the same frames it is reported on.

## EXP-ENC-12: how steady is the detector on a fixed camera — within 30 rows look to look (2026-11-28)

**Why:** the game-start hook (`S38_FieldRoi`) accepts a field only when two detections in a row
agree. "Agree" needs a number: wide enough for the detector's own jitter, far narrower than a
camera being moved.

**Method:** nine frames from each of two games with the camera fixed (Lakefront outdoors, the blue
dome), taken 5 s, 8 s and 150 s into three segments spread across the game. `fieldroi` on each;
its "field rows far..near" compared.

**Result:**

| game | far edge, all nine | near edge, all nine | largest change between looks 3 s to 2.5 min apart |
|---|---|---|---|
| Lakefront | 178–199 (21 rows) | 1400–1417 (17) | 16 far, 17 near |
| blue dome | 288–320 (32) | 1610–1691 (81) | 20 far, 30 near |

All 18 frames were accepted (dome colour share 0.72–0.75).

**Conclusion:** `AGREE_ROWS=96`: above everything measured, including the 81-row drift of the
dome's near edge across a whole game, and a fraction of what re-aiming the camera does (the field
moves by hundreds of rows). Two games, one camera position each; no data from a camera actually
being raised or turned.

**The hook, as built:** off by default (`auto=0`). With `auto=1`, when recording starts it turns
the bands off, waits `settle_secs` (60; Mark: the camera may not be fully extended or lined up
yet), then looks up to five times and installs the bands only when two looks in a row agree;
otherwise the encoder stays at stock. Bands go off again when recording stops, and at boot if the
last session left them on. `verify/test_fieldroi_hook.sh`: 26 checks, eight deliberate breakages
each caught, also run under the camera's busybox `ash`.

**On the camera (build 4925 flashed the same day), manual trigger at home:** the mechanics work.
Login with the credentials read from `S99_NetState`, snapshot, detector at 75 s per look, look 1
`387..1732`, look 2 `390..1735`, "agrees", bands installed 180 s after the trigger, `S37_RoiQp`
applied all three with matching kernel echoes; switched off again afterwards.

**But what it accepted was not a field.** The camera was looking at a TV showing a dark navy web
page. The detector returned an outline with scores 0.33–0.46 (the dome scores 0.30–0.45), the
middle colour was R 62 G 68 B 90 (spread 28, just over the 24 needed to count as a colour) and
95 % of the claimed rows matched it. Two looks at a still scene agree by construction. So the
three checks together — outline found, one dominant colour, two looks agree — establish "a still
scene dominated by one colour", not "a pitch". Harmless at home; at a game it matters in one
case: the camera sits still pointing somewhere else (on the ground, at the sky) for the three
minutes after the settle wait, gets bands for that, and is put up afterwards. Nothing re-checks
after the bands are installed. Not fixed. [Fixed the same day, differently from either candidate
below where colour is concerned: EXP-ENC-13.] Candidates: look again some minutes after installing and
redo the detection if the field has moved; require a stronger colour (measured fields: spread 46
to 118; needs the 23 archived games sampled before choosing a line).

**With a pitch on the TV (the Lakefront clip, fullscreen):** look 1 `196..1641`, look 2
`173..1636`, agreed, bands `0–480 / 480–992 / 992–1840` installed 166 s after the trigger and
applied. **With the picture shifted down by a third between look 1 and look 2** (standing in for
a camera moved mid-detection): look 1 `176..1623`, then looks 2–5 were all refused by the colour
check and the hook gave up with the encoder at stock, 8 minutes after the trigger. So look 1 was
never used alone, which is the point — but the path taken was "refused", not "two outlines that
differ"; that second path has only run in the offline test. The TV's picture of the pitch sits
right on the colour line (channel spread 23–25 against 24), so this setup cannot say more.

**Review, same day (four independent reviews before merge).** Two things bear on this entry.
(1) The gap is wider than a dark web page: run through a port of the detector, a flat green
frame, a flat sky-blue frame and a sky gradient are all accepted with bands (grey, black and
noise are refused). Reproduced with the real binary for flat green and pinned in
`verify/test_fieldroi.sh` as KNOWN GAP. A camera lying on grass or pointed at the sky is the
realistic case. (2) The hook as flashed in 4925 had defects of its own, now fixed in source and
tested (41 checks) but not on the camera: its bands stayed on if it was switched off or its
settings were rejected mid-game; it read the last "recording ENABLED" line even when that was
from before the last reboot; a trigger file left while it was off fired later. None of them
explains the false accept above, which is the detector's.

## EXP-ENC-11: the field-colour check reads the colour from the field — blue turf accepted (2026-11-28)

**Why:** `fieldroi` refused any frame whose claimed field rows were not mostly green. The indoor
dome is blue turf (`flash__2026.03.21_vs_Cuyahoga_Valley_SA_home`, same camera, full-size pitch),
so there it could only be used with the check switched off. Mark: no manual bypass; sample the
middle of the field and use that as the field's colour.

**Method:** the field's colour is the per-channel median of a patch in the middle of the claimed
field (middle 30 % of the width, middle 40 % of the rows). It must be a colour (brightest channel
>= 40, spread between channels >= 24). Then the share of the claimed rows (centre 70 % of the
width) within a tolerance of that colour, in channel shares r/(r+g+b), g/(r+g+b), must be >= 60 %.
Tolerance swept on four outdoor games, the dome, camera snapshots of a room, and blank frames;
each also with the outline deliberately moved (up 35 %, down 35 %, twice as tall).

**Result** (share of claimed rows in the field's colour):

| frame | middle colour (R,G,B) | tol 0.06, outline as found | tol 0.08, as found | tol 0.08, outline moved |
|---|---|---|---|---|
| Lakefront | 140,143,97 | 0.92 | 0.96 | 0.90–0.97 |
| Chili | 111,142,63 | 0.81 | 0.86 | 0.77–0.84 |
| Fairport | 89,95,47 | 0.76 | 0.86 | 0.70–0.79 |
| Niagara | 137,131,58 | 0.83 | 0.89 | 0.76–0.88 |
| blue dome | 26,60,144 | 0.64 | **0.75** | 0.47–0.63 |
| room, desk | 61,61,61 | refused: not a colour | | |
| room with a TV | 80,78,78 | refused: not a colour | | |
| grey / black / black-and-white game frame | | refused: not a colour | | |

Tolerance 0.08 chosen: the dome clears the 60 % line with margin (0.06 left it at 0.64).
`--min-green` is removed; nothing turns the check off. `verify/test_fieldroi.sh` now also requires
the reference frame in black and white to be refused for that reason, the old option to be an
error, and (given a fifth argument) a blue-turf frame to be accepted. On the camera (build 4924)
the new binary accepted the dome frame, wrote bands 112–592 / 592–1040 / 1040–1824, and the
daemon applied them; 79 s at `nice 19`.

**What the check is worth — less than it looks.** With the outline moved, the outdoor frames
still score 0.70–0.97: grass beyond the touchline and trees are the field's colour too, so the
check cannot tell a misplaced outline from a good one outdoors. (The old green-only check could not
either.) On the dome it can, because the surroundings are yellow. It also accepted yesterday's
camera snapshot of the TV showing a pitch (middle colour 125,160,172, share 0.64), which the
green-only check had refused. So it guards against "this is not a field at all" — a blank frame,
night vision, a room with no dominant colour — and nothing more.

**Not covered:** the dome is one frame, and the model's keypoint scores there are 0.30–0.45
against up to 0.87 outdoors; its far line was about 125 rows too low (the known direction, inside
the 200-row padding). A misplaced outline needs a different check — the obvious one is agreement
between two or three snapshots taken seconds apart — and that is not built. [Built the same
day as `S38_FieldRoi`, and it does not do this job: two looks at a still scene agree whether or
not the outline is right. EXP-ENC-12.]

**Also read, from the archive:** the one Reolink game on this dome pitch,
`flash__2026.03.21_vs_Cuyahoga_Valley_SA_home` (full-size pitch, same framing), ran at about
12.5 Mbps with slice QP 31–33, under the cap. The outdoor games above sit at the cap at QP
34–35. So a dome game is the less starved case; it is still the available winter test.

## EXP-ENC-10: which QP grading for field bands — three bands at -10/-6/-3 (2026-11-28)

**Hypothesis:** at the camera's fixed bitrate, bands graded by depth (strong far, weak near) put
more quality into the far field than one rectangle over the whole field, for the same cost outside.

**Method:** the first 2 s of the EXP-ENC-02 clip (Lakefront, segment 19:21; field rows 161–1473 by
its confirmed polygon). x265 `-preset fast`, CRF, keyint 40, no B-frames, cutree off, AQ on, windows
as ffmpeg `addroi` rows. For each layout the CRF is searched until the output is the camera's own
size for those 2 s (5,242,040 B, 20.97 Mbps) within 1.5 %, so a window cannot add bits. Luma PSNR
against the source in five full-width bands.

**Result** (PSNR-Y change against no window, dB):

| layout | CRF shift | above far line 0–127 | far 128–447 | mid 448–895 | near 896–1535 | foreground 1536–2159 |
|---|---|---|---|---|---|---|
| none (CRF 30.32) | — | 38.97 | 39.54 | 35.40 | 32.59 | 32.27 |
| one rectangle −6 over rows 128–1535 | +1.97 | −2.23 | +1.73 | +1.76 | +1.97 | −3.06 |
| two bands: 128–511 at −10, 512–1535 at −4 | +1.73 | −1.87 | +4.66 | +0.94 | +0.74 | −2.67 |
| **three bands −10 / −6 / −3** | +1.67 | −1.85 | **+4.70** | **+2.19** | +0.03 | −2.58 |
| three bands −12 / −8 / −4 | +2.18 | −2.33 | +5.37 | +2.93 | +0.09 | −3.32 |
| far band only, −10 | +0.55 | −0.59 | +5.88 | −0.73 | −0.84 | −0.86 |

**Conclusion:** hypothesis holds. Against the one rectangle, three bands at −10/−6/−3 give the far
band 3 dB more and the mid field 0.4 dB more, cost the foreground and the strip above the far line
slightly less, and leave the near field where it was with no window instead of +2 dB. Nothing on
the field gets worse than stock. On game footage a field window does buy something across the
field, unlike the TV scene of EXP-ENC-09, because here the foreground pays for it.

**Chosen default: `fieldroi --bands -10,-6,-3`.** Not −12/−8/−4, although it measures higher here:
the camera's rate control has a QP floor of 25, the stream runs near 34–35 and a field window pushes
that up about 2, so −10 already puts the far band at about 26. A stronger far delta would run into
the floor on the camera in a way x265 does not model. Far-only is the cheapest way to +5.9 dB in the
far band but makes the rest of the field slightly worse, which is not the brief.

**On the camera (build 4924), the same day:** the new `fieldroi` on the SD card read a real game
frame (a 7680x2160 JPEG of this game), wrote `win0=0,0,7680,464,-10`, `win1=0,464,7680,416,-6`,
`win2=0,880,7680,752,-3`, and `S37_RoiQp` applied all three with matching kernel echoes within
30 s, then cleared them when the config was turned off. The far band starts at row 0 there because
the 200-row far padding reaches the top of the frame; the strip above the far line is about 2.5 %
of the stream (EXP-ENC-02).

**Limits:** x265 is not the camera's encoder; the source is already the camera's compressed
output, so PSNR is against that, not the scene; one clip, 2 s; sizes matched within −1.3 % to
+0.7 %, worth roughly 0.1 dB. The band cuts (22 % and 56 % of the field's height) were chosen, not
searched. Not yet run on a live game: the picture effect of this grading on the camera is
unmeasured. **The measured layout is not the one `fieldroi` writes:** the table's bands sit at
the field's own rows (128–447 / 448–895 / 896–1535), while the tool pads 200 rows above and
below (0–464 / 464–880 / 880–1632 for this game, as run on the camera). Its −10 band is 464
rows, not 320, and takes in rows 0–127, which lose 1.85 dB in this experiment. The padded
layout has not been measured.

## EXP-ENC-09: build 4923 on the camera — ten windows work, lower index wins an overlap (2026-11-28)

**Hypothesis:** the `ROIQP_MULTIWIN` handler patch behaves on the real kernel as it does under
qemu: windows on different indexes are held independently, and a bad index harms nothing. Open
question the harness could not answer: what the codec does where two windows overlap.

**Setup:** build 4923 flashed (pre-flight `test_setroi_patch.sh … multiwin` 20/20; 47 s upload,
back in 88 s). Camera at home filming the generated far-ball clip (EXP-ENC-08 b) fullscreen on the
4K TV, so the TV picture spans camera x 1470–6020 and the balls are ~9 px. Starvation as before
(`setevbr … ByteRate=150000 FrameRate=20000`, 1.2–1.3 Mbps). Detail = mean |Laplacian|.

**Result 1 — index handling.** `setroi` on indexes 0, 3 and 9 each echo their own QP and
rectangle. Indexes 10, 999999999 and −1, and path 7, print the echo and then nothing happens:
same PIDs for `device`/`router`/`recorder`, clean `dmesg`. The refusal is silent by design.

**Result 2 — two windows are independent** (A = index 0, B = index 3, disjoint rectangles in the
TV picture, QP −8, exposure Auto, 20 s scored per capture; change against no-window at 1.20 Mbps):

| windows set | detail in A | detail in B |
|---|---|---|
| A only | +5.6 % | −5.5 % |
| A and B | +2.3 % / +3.1 % (repeat) | +4.7 % / +6.6 % |
| B only (A disabled, B untouched) | −1.3 % | +8.1 % |

A keeps its gain when B is added and B keeps its gain when A alone is disabled. On 4922 the second
write would have replaced the first. (A second no-window capture taken before the starvation had
settled, at 2.4 Mbps, read −0.3 % / +0.1 %.)

**Result 3 — overlap: the lower index wins.** "Pitch" = the whole TV picture (56 % of the frame),
"far" = rows 128–831 of it. Exposure locked. Slice QP is the P-frame mean from the bitstream.

| windows | slice QP | detail, far band |
|---|---|---|
| none (two captures) | 35.8 / 35.8 | 3.30 / 3.38 |
| pitch −6 on index 0 | 39.3 | 3.32 |
| far −12 on index 0 | 40.2 | 3.71 |
| far −12 on index 9 | 39.9 | 3.62 |
| index 0 = pitch −6, index 1 = far −12 (three captures) | 39.9 / 39.8 / 39.2 | 3.39 / 3.36 / 3.31 |
| index 0 = far −12, index 1 = pitch −6 (three captures) | 43.6 / 41.4 / 41.3 | 3.68 / 3.57 / 3.47 |

With the broad window on the lower index the far band behaves exactly like pitch −6 alone, in
both the QP and the detail; swapped, it behaves like far −12. The ranges do not overlap. So a
nested or staircase layout must put the most specific window on the lowest index.

**Result 4 — a window over nearly everything that moves buys almost nothing.** Pitch −8 raised
the frame QP from 35.8 to 42.8, so the pitch itself went from ~35.8 to ~34.8. Far −12 put the far
band at ~28 (the unstarved reference is 28) and the rest of the pitch at ~40. In this scene the
room is static, so the pitch already has nearly all the bits; on a real game the field has ~36 %
(EXP-ENC-02), so a field window has more to take there. The far-band window is the result that
transfers.

**The ball count did not work at this size and is not reported.** With ~9 px balls the no-window
captures scored *above* the unstarved reference (2.5 and 3.5 on-track sightings per frame against
2.2), and the two disagreed with each other (off-track blobs 13.0 and 4.6 per frame). Two causes
found: the reference's own "tracks" include blobs that repeat at fixed spots (three spots account
for 100 of ~190 repeats), and counting blobs on a track cannot tell a moving ball from a stale copy
of one. The second applies to EXP-ENC-08's count too: its direction is backed by the contrast and
artefact numbers there, but the "59 % of reference" figure should not be leaned on. What did
separate cleanly here is false bright blobs off the tracks: 13.0 / 4.6 per frame with no window,
5.7 with pitch −8, 0.9 with far −12 (reference 0.0).

**Also learned:** `SetEnc` with unchanged values does not re-apply rate control, and an
unsupported bitrate (16384) is rejected with code 1 — so the "restore" after a `setevbr` must be a
real change through an allowed value (3072…10240, 20480) and back, checked in `/proc/vencrc/info`
(`bitrate(gop)` 41943040). A restore that did neither left the main stream at 1.2 Mbps for a few
minutes mid-session (not recording). The 4922 daemon-logging defect is fixed in 4923.

**Limits:** one scene, re-photographed off a TV; one capture per single-window setting; detail is
a proxy, not a detector; emulated starvation at 1.3 Mbps.

## EXP-ENC-08: the ROI window on the camera — it moves bits, and far balls survive (2026-11-27)

**Hypothesis:** with the stream held at a fixed bitrate, a window with a negative QP delta takes
bits from outside it and spends them inside, and that is enough to keep a far ball visible.

**Setup:** build 4922 flashed (the `setroi` format-string fix; `setroi` then echoes
`QP = -6, QPMode = 1`). Camera at home, exposure locked, filming a TV. Two looping clips driven from
Chrome so every capture sees the same content: (a) 60 s of the Lakefront full-field video from
YouTube at 7680×2160; (b) a generated 10 s clip — a still of that panorama darkened to pitch-like
levels, with ten ~6 px white balls running back and forth along fixed far-side rows, player-sized
blocks and grass shimmer. Starvation emulated with `setevbr … ByteRate=150000 FrameRate=20000`
(1.2 Mbps), because these clips need only 2–4 Mbps unstarved. Windows set with `setroi`, mode 1.

**Result (a), real footage, 60 s per capture, two alternating repeats, keyframes scored:**

| | no window | window −8 on rows 96–1119 |
|---|---|---|
| bitrate | 1.23 / 1.20 Mbps | 1.20 / 1.20 Mbps |
| slice QP | 32.6 / 32.4 | 37.0 / 36.6 |
| detail, far field (inside) | 2.92 | 3.07 (×1.049) |
| detail, mid field (inside) | 4.46 | 4.59 (×1.029) |
| detail, room upper (inside) | 1.14 | 1.29 (×1.129) |
| detail, TV sideline (outside) | 4.69 | 4.29 (×0.915) |
| detail, room lower (outside) | 2.62 | 2.41 (×0.920) |

Repeats agree to 0.1–0.4 %. Unstarved (5 Mbps allowance, clip needs 2.2) the same window raises
the bitrate instead (2.17 → 2.87 Mbps) and inside-window detail by 19–50 %, outside unchanged.
So: coordinates are pixels, negative is better, and the rate controller compensates by raising
the frame QP — about 29 inside and 37 outside here.

**Result (b), synthetic balls, 200 frames per capture.** Small bright moving blobs (peak ≥ 18
grey levels over the capture's own static background) counted in the far band, split into those
on the tracks the reference capture draws (real balls) and those off them (artefacts); chance
on-track hits subtracted.

| condition (all but the first at ~1.33 Mbps) | slice QP | real balls / frame | vs reference | artefacts / frame | median peak |
|---|---|---|---|---|---|
| reference, unstarved (3.6 Mbps) | 28 | 3.22 | 100 % | 0.00 | 35 |
| starved, no window | 34.5 | 0.35 | 11 % | 5.36 | 18 |
| starved, no window (repeat) | 34.4 | 0.27 | 8 % | 4.01 | 19 |
| starved, window −8 on rows 128–1279 | 39.1 | 1.89 | 59 % | 0.82 | 25 |
| starved, window −12 on rows 160–543 | 39.7 | 1.86 | 58 % | 1.14 | 28 |

**Conclusion:** hypothesis holds. At the same bitrate the window took far-ball detections from
about a tenth of the reference to about six tenths, and cut false bright blobs by a factor of
four to six. A −8 window over the whole pitch and a −12 window over the far band alone did
equally well on the count; the far-band one kept more contrast. Also shown end to end on the
camera: `wget` snapshot → `fieldroi` (79 s) → `roi.conf` → `S37_RoiQp` applied it within 30 s.

**Limits, all real:** the balls are synthetic and re-photographed off a TV that the camera cannot
focus on, so even the reference sees only 3.2 of 8 far balls per frame above threshold; the
starvation is 1.3 Mbps on a quiet scene, not 20 Mbps on a game; one capture per window setting;
a threshold detector, not ours. `fieldroi`'s grass-colour check rejected the TV picture (blue
cast) and was bypassed for the end-to-end run, so it is still untested on a real pitch. A first
version of the ball score matched frames by a timing marker that turned out unreadable in the
camera's view; those numbers were wrong and are not reported. `/proc/hdal/venc/info` never lists
the window. With the default disabled config `S37_RoiQp` in 4922 logs nothing (fixed in source).
**Added 2026-11-28:** the on-track count cannot tell a moving ball from a stale copy of one
(EXP-ENC-09), so treat the percentages in table (b) as direction, not size.

## EXP-ENC-07: first session on the camera — baseline, no-flash levers, detector on the camera (2026-11-27)

**Setup:** camera at home on build 4921 (found at 192.168.86.22; neither address in the repo was
right), pointed at a TV showing a soccer broadcast that fills ~55 % of the frame. Exposure locked
(Manual, shutter 125, gain 1). Live main stream captured over RTSP
(`verify/stream_quality.py capture`); QP read from slice headers. Nothing flashed.

**Results, all observed on the hardware:**

- **The trace was right.** `/proc/hdal/venc/info` PATH CONFIG for out 0: `bitrate 20971520`,
  `enc_ms 6000`. ROI table empty.
- **Rate control is EVBR, not CBR.** `/proc/vencrc/info` is the kernel's real RC state
  (`/proc/hdal/venc/info` shows the app's request, and did not change when the kernel's did). EVBR
  holds QP at its "still QP" of 32 when the scene does not demand the bitrate: this scene ran 7.6–
  9.1 Mbps at QP 31–32 against a 20.97 Mbps allowance. Setting `bitRate=5120` pins it at the cap at
  QP 33–36, the game-footage level.
- **`gop` through the API works, and is currently 2.** `gop=1` → kernel GOP 20; `gop=2` → 40.
  Keyframe share at 5 Mbps: 24.0 / 22.6 % at GOP 20, 16.5 / 11.8 % at GOP 40 (two alternating 40 s
  captures each). Mean P-slice QP 33.55 / 33.80 vs 33.24 / 33.99: no difference visible above the
  noise of a live TV picture. The June/July game footage has GOP 20, so the camera was at `gop=1`
  for those games.
- **`apply_optimal_settings` is broken on this camera.** `SetEnc` with `gop=40` returns
  `rspCode -13 "set config failed"` and changes nothing, including the bitrate sent in the same
  call. It should send `gop=2`.
- **`setroi` bug reproduced on the real kernel.** `setroi 0 0 1 -6 1 0 760 7680 900` echoes
  `QP = 0, QPMode = 0`, as `verify/test_setroi_patch.sh` predicted. The write to the mode-0555
  node succeeds. The ROI table stayed empty after that enable (QP 0); whether it lists a window
  with a non-zero QP is for build 4922 to show.
- **The kernel encodes past the "ceiling".** A `setevbr` write with FrameRate given as `20` — the
  argument is in thousandths, so the kernel took 0.02 fps and the per-frame budget became
  effectively unlimited — ran the main stream at **29.7 Mbps, QP 28, 20.07 fps**, nothing dropped,
  for over a minute. `device` did not notice or re-apply. Re-sending `SetEnc` restored its own RC.
  That write also zeroed the max-frame-size and tolerance fields, which the command cannot set.
  `setevbr`'s GOP argument changed the RC's own count (80) but not the keyframe cadence (still 40).
- **`fieldroi` runs on the camera.** Pushed to the SD card (the camera could not fetch from the PC
  through the Windows firewall; a one-shot `tcpsvd` receiver and md5 check did it). On the camera's
  own `cmd=Snap` JPEG (fetched locally with `wget` in 0.4 s): **82 s at nice 19**, MemAvailable
  120.7 → 98.0 MB, and it refused the scene (13 % grass in the claimed rows), which is correct for
  a room with a TV in it. The live stream ran 19.53 fps during the run against 20.0 before and
  after, with no gap over 87 ms.

**Conclusion:** every offline prediction that could be checked held. Two things are new: the mode
is EVBR with a QP-32 floor on quiet scenes, and the unit of `FrameRate` in the debug commands.
Not yet done: a controlled higher-bitrate run (FrameRate 20000), and everything that needs the
4922 flash. A live TV picture is too variable for small A/B differences; a looping clip would fix
that.

## EXP-ENC-06: the 20.5 Mbps ceiling fully mapped — enforced in `device`, not the kernel (2026-11-27)

**Hypothesis (from EXP-ENC-05):** the provisioned 20,971,520 is the ceiling; the instruction that
rejects a higher value is somewhere behind it, probably in the kernel.

**Method:** two subagents in parallel, one on `device`, one on the kernel modules
(`kflow_videoenc.ko`, `kdrv_h26x.ko`, `nvt_vencrc.ko`, `kdrv_builtin.ko`). Each concluded the
rejection was on the other's side. Resolved by searching `device`'s strings for bitrate messages
and following the one that names the rule; decisive lines re-read with objdump.

**Result:** the rejection is in the HDAL library statically linked into `device`: validator
`5c16b0`, `cmp w4, w3 ; b.ls` at `5c1a50`, RC bitrate (`port+228`) against PATH_CONFIG bitrate
(`port+28`), error text `"path config bitrate(%lu) must be >= HD_H26XENC_CBR: bitrate(%lu)."`,
returns −1. `b.ls` passes on equality, which is exactly why 20480 kbps works and 21504 does not.
The kernel has no bitrate bound: `NMR_VdoEnc_SetCBR` stores and forwards. The provisioned value
sizes the output bitstream ring (byte rate × buffer ms; ~15.7 MB now) out of a 768 MiB pool; an
oversized frame is dropped with a log line, not overrun. The five other loads of `0x1400000` in
`device` are Q20 constants in an unrelated gain table. The `setcbr` debug command parses without
`setroi`'s overlap bug and reaches the unchecked kernel setter.

**Conclusion:** one number at two instructions (`4983b8`, `48c098`), one comparison (`5c1a50`),
one buffer. A higher bitrate can be tried with no flash through `setcbr`; raising it properly is a
two-instruction `device` patch plus the existing `router` cap. Neither tried. The device-side
agent's statement that userspace has no such comparison was wrong, and the kernel-side agent's
that it must be in userspace was right; the buffer-length field (6000 ms) and the recorder's
tolerance of a faster stream are inferred, not verified.

## EXP-ENC-05: where the 20.5 Mbps ceiling is — `device` provisions the main path at exactly 20,971,520 bps (2026-11-27)

**Hypothesis:** the bitrate ceiling is a provisioned constant, not a hardware limit (the earlier
notes guessed "computed dynamically… likely kdrv_h26x.ko").

**Method:** static trace of the extracted firmware by a subagent, then its decisive claims re-read
with `aarch64-linux-gnu-objdump` against `app_extracted/device`.

**Result:** at VMA `4983b8` `device` loads `0x1400000` (20,971,520 = 20480 kbps × 1024) for the
main path, selects it with `csel` on a per-path flag, stores it into a config struct and calls
`hd_videoenc_set` with param 2 (`PATH_CONFIG`) at `498414`. A second load at `48c098` goes to
`obj+0x2894`. This reproduces the measured boundary exactly: 20480 kbps equals the provisioned
maximum and is accepted; 21504 (22,020,096 bps) exceeds it and is rejected. No constant in the
(20480, 21504] window exists in `router`, and no HEVC level table or `22000000` literal exists in
any of the binaries (a level-4.1 explanation I had floated is wrong).

**Conclusion:** hypothesis supported, not proven. The instruction that actually rejects was not
found — the bitrate-only setter clamps rather than rejects, so the refusal is in the full-config
path or behind the ioctl in `kflow_videoenc.ko`. Five further loads of `0x1400000` in `device`
(`55b2a0`–`55b4cc`) are uncharacterised, and the bitstream buffer is sized from this value. No
patch built. Two no-flash readings settle the rest: `PATH CONFIG` in `/proc/hdal/venc/info`, and
`dmesg` after a rejected `SetEnc`. Detail: `reolink-duo3-tweaks/docs/FAR_FIELD_BITS.md`.

## EXP-ENC-04: can the field be found on the camera — the outline model in plain C (2026-11-27)

**Hypothesis:** `field_outline_v2` is accurate enough to set a full-width ROI window's rows, and
small enough to run on the camera with no runtime.

**Method:** (a) the ONNX model on 5 frames from the middle segment of every 2026 Reolink game,
predicted top row (min y of far keypoints) and bottom row (max y of near keypoints) against
`field_polygon`. (b) `reolink-duo3-tweaks/fieldroi/fieldroi.c`: the network hand-written in C,
weights exported to a flat file; `verify/test_fieldroi.sh` compares it with onnxruntime on the same
frame, host build and static aarch64 build under qemu.

**Result:** (a) 14 human-verified games: far edge median +19 rows (too low), range −47…+152, worst
single frame +179; near edge median −93 (too high), range −493…+46, worst frame −642. The four
worst near errors are the games whose pitch runs to the bottom of the frame. Within-game scatter
~15 rows. The five `gamedata`-sourced polygons disagree with the model by 250–530 rows and repeat
across different games; they look stale, not the model. (b) keypoints within 0.25 px (768×384
space) of onnxruntime on four games; aarch64/qemu identical to host; 2.3–4.1 s and ~60 MB peak
(45 MB of it the mapped weights) on desktop x86. The network returns a confident-looking outline
for a uniform grey or black frame, so the tool adds a grass-colour check (87–93 % on real field
rows, 0 % on blank frames).

**Conclusion:** feasible. 200 rows of padding above covers every measured far-edge error, and that
padding is cheap. The near edge is the weak side where the pitch fills the frame. The 14 games were
likely in the model's training set, so these errors are optimistic; four unseen July games have no
polygons to score. Nothing has run on the camera: time, free memory and a frame source there are
all unmeasured.

## EXP-ENC-03: how much of the stream lands inside the field polygon — about a third (2026-11-27)

**Hypothesis:** most of the bitrate is spent outside the field.

**Method:** the EXP-ENC-02 clip and x265 proxy (fixed QP 35, 2 s). Three encodes: whole frame;
everything outside the confirmed `field_polygon` blacked out; everything inside it blacked out.
Separately, read `field_polygon` from every 2026 Reolink `game.json` on F: (23 games) for where the
field sits in frame.

*Note added 2026-11-28 (review): the count of 23 polygons was not re-checked against
EXP-ENC-04, which found 14 human-verified polygons, five `gamedata`-sourced ones that look
stale, and four games with none. If the stale five are among the 23, the row ranges below are
wider than the truth. The conclusion (no fixed window fits) does not depend on it.*

**Result:** whole 6,197,970 B; field only 2,264,092 B (36.5 %); outside only 4,206,529 B (67.9 %;
the two sum to 104 % because each carries its own mask edges). The polygon is 35.1 % of the frame
and 57.9 % of its own bounding rows. Across the 23 games the far touchline's top row is 110–543
(median 219) and the near touchline's bottom row 1283–2154 (median 1760); x extent is nearly full
width in all of them.

**Conclusion:** confirmed — roughly 65 % of the stream goes outside the field. One full-width ROI
window on the field's rows would recover most of it (estimated field share 36 % → ~60 %); following
the polygon needs the ten-window or QP-map routes (→ ~80 %). The window cannot be a fixed default:
the field's rows differ by hundreds of pixels game to game. Same single-clip, x265-proxy caveats as
EXP-ENC-02; the "→ 60 % / 80 %" figures are arithmetic on these shares, not measurements.

## EXP-ENC-02: what bitrate would hold far-ball detail — the far band is 4 % of the bits (2026-11-27)

**Hypothesis:** the far field needs a higher bitrate than the 20.5 Mbps the camera accepts.

**Method:** 10 s of `heat__2026.06.10_vs_Lakefront_SC_away` (segment 19:21). (a) Slice QP from the
bitstream headers (`ffmpeg -c copy -bsf:v trace_headers`). (b) Proxy for where bits go: the first
2 s cut into four full-width bands, each re-encoded with libx265 `-preset fast`, fixed QP 35 and
29, keyint 20, no B-frames, AQ off; compare sizes.

**Result:** (a) slice QP 34–35 on keyframes, 33–35 (mean 34.2) on other frames; allowed range is
25–51. (b) Share of bits at QP 35: rows 0–159 (above far touchline) 2.5 %; far band 160–479
**4.4 %**; rest of pitch 480–1471 45.1 %; foreground 1472–2159 **48.0 %**. Cost of QP 35→29: whole
frame ×1.51; far band ×1.67 (≈0.7 Mbps of a 20.7 Mbps stream).

**Conclusion:** hypothesis is true but points the wrong way. A uniform stream at QP 29 needs
31 Mbps by this proxy (a floor, since the source is already quantised) to ~41 Mbps by the
6-QP-doubles rule — beyond anything the cap search has reached. The far band alone needs under
~1.5 Mbps. Raising the cap puts ~4 % of the new bits where they are wanted; a far-band ROI window
does the same job inside the existing budget. The QP 28–29 target itself is an estimate from
quantiser step sizes, not a measured detection threshold. One clip, one game; x265 is not the
camera's encoder; per-block QP after the camera's AQ is not readable.

## EXP-ENC-01: where the Reolink main stream's bits go on game footage — keyframes take a third (2026-11-27)

**Hypothesis:** far-field blockiness is bit starvation, and the stream is at its cap during
games, so only moving bits can help.

**Method:** `reolink-duo3-tweaks/verify/stream_quality.py` on archived raw segments
(`F:\Heat_2012s\2026.06.10 - vs Lakefront SC (away)` segment 19:21, `…2026.07.12 - vs Niagara
Falls…` segment 10:00). Packet sizes for the keyframe split (exact, no decode); 100 decoded frames
from 2:00 for per-region blockiness (step energy on the 8/16/32/64 px coding grid over step energy
off it) and detail (mean |Laplacian|), regions taken inside the confirmed field polygon. Offline;
camera disconnected.

**Result:**

| | Lakefront | Niagara Falls |
|---|---|---|
| video bitrate | 20.71 Mbps | 20.57 Mbps |
| keyframe interval | 20 frames | 20 frames |
| keyframe share of bits | 34.1 % | 39.0 % |
| mean keyframe / other frame | 894 / 90.9 KB | 1023 / 84.1 KB |

Lakefront far band: detail 8.70 on keyframes → 7.36 on the last frame of the cycle (−15 %); near
band 34.0 → 32.0 (−6 %). Far-band blockiness excess on the 8/16 px grid is ~2× the near band's
(0.049/0.078 vs 0.025/0.033). The HEVC decoder exports no per-block QP (`export_side_data
venc_params` returns nothing for hevc), so QP is not read directly.

**Conclusion:** hypothesis holds — the stream is at the cap, so levers must move bits. The
largest single consumer is the 1 s keyframe cadence, which is a setting (`gop`, API range 1–2),
not firmware. Try `gop=2` before the ROI window. Both are untested on hardware; the on-camera
protocol, including the rate-limited-scene precondition, is in
`reolink-duo3-tweaks/docs/FAR_FIELD_BITS.md`. Two games, one segment each: enough to rank
the levers, not a distribution.

## EXP-BALL-72: PHASE 2 COMPOSED VERDICT — three-arm multi-geometry decisive experiment (2026-07-24)

**CLOCK PROVENANCE ((r).1):** the fleet ran ~2.2 h slow through 07-24; the laptop was
NTP-corrected ~16:20 true; the server stayed on the slow clock until after banking
(sync moment noted below). Laptop artifacts after 16:20 carry true time; server
artifacts carry the slow clock. Ordering provenance is by git history (every
pre-statement (h)–(s) committed before its number existed), not wall clocks.
SYNC MOMENT: post-banking, server read 21:13:29 pre-sync → 21:13:47 post (offset
had already converged to ≈0 on its own during the evening; day-time server stamps
remain ~2.2 h slow).

**Design:** mg_ctrl / mg_geo (gray3geo) / mg_norm (per-camera scale-norm) trained on
the same 21-game multi-geometry store (label-identical twins); referee =
compose_verdict (final rule set @ 4a0d63e (now 3b6dee6), hierarchy per (i)/(j)/(k)); instruments
SPC-18k / SPC-134 / FAIR-6k^ / IRON-18k* (stress), each reported WITH its measured
ruler ratio per (m).2; viewport tier = Pittsford-human 640 GT views (500 div-sampled
+ 140 blind ext-div) + the app viewport.

**DETECTOR TIER (12/12 pkls; ratios: SPC 0.78, FAIR 2.54, IRON 1.07):**
- geo vs ctrl: SPC rows zero (SPC-134 argmax +0.261, pm=0.060, HARD strata 0.618 vs
  0.314 — real but venue-local); FAIR-6k argmax DECISIVE −0.217 (pm=0.004);
  **(j) DISQUALIFIER fires.**
- norm vs ctrl: all SPC rows zero; FAIR-6k argmax DECISIVE −0.217; **DISQUALIFIER.**
- geo vs norm: pattern 4, nothing separates.

**VIEWPORT TIER (640 human GT views, capture@600px / median |Δcx|):**
| source | ALL | original-500 | ext-div-140 |
|---|---|---|---|
| champion (hn4+v7) | 0.542 / 450px | 0.452 / 710px | 0.864 / 122px |
| mg_ctrl | 0.644 / 294px | 0.630 / 299px | 0.693 / 222px |
| mg_geo | 0.636 / 294px | 0.622 / 293px | 0.686 / 356px |
| mg_norm | 0.662 / 290px | 0.638 / 294px | 0.750 / 232px |
| **App viewport (camera framing)** | **0.759 / 207px** | 0.708 / 211px | 0.943 / 126px |

Set composition caveats: div-sampled (failure-mode-weighted, (h): 56% stoppage);
ext-div = arm-vs-champion divergence frames (selects arm failures by construction).

**READS:**
1. **Arms do not separate at the viewport tier** — geo 19v22 / norm 28v22 event flips
   vs ctrl: zero. Combined with the detector tier: **pattern 4 among arms; no
   promotion** ((k).1: parity is not a win, and adoption requires a viewport win).
2. **The (r).2 SURPRISING branch fired:** geo/norm ride at ctrl parity despite
   rulers measured broken 1.7–2.8x on this game — the tracker's temporal machinery
   absorbs the size-conditioning damage that destroyed raw argmax. This is the
   (k).2 divergence measurement: the detector-tier veto stands formally, but what
   the pipeline consumes is far more robust than the argmax rows implied.
3. **Champion vs the app's camera framing on the Dahua holdout: the app's framing wins decisively on this
   failure-mode set** (ev5v18, sign p≈0.011; 0.759 vs 0.542). Cross-camera product
   transfer remains unsolved — consistent with the interpolation headline, NOT
   contradicting the frozen Reolink benchmark ("we crush the app's framing" was primary-family).
4. **All three mg arms beat the champion on Pittsford** (0.63–0.66 vs 0.45 on the
   original set) — a DATA effect (ctrl shows it too; arm-independent): Dahua in
   training closes most of the Dahua viewport gap. Coverage is the lever, again.
5. **Fairprobe = branch (q)(b):** the 2.54 band correction recovered geo 0.017→0.126
   (7x) but ctrl holds 0.246; veto stands; residual = intra-band waviness and/or
   appearance transfer — split by the ray-geometry fix. The (q) operator-diversity
   reading applies: venue-local gain is not fatal for THIS operator's self-covering
   fleet, but nothing here earns adoption tonight.
6. **Unified-mechanism test: NOT supported** — geo's SPC gains are ruler-error-
   independent (corr −0.001 / 0.117; SPC-134 flips 10v0 split 5/5 across error
   halves). The channel uses real venue-local signal; it is not merely a learned
   ruler correction.

**MECHANISM APPENDIX — one bug class, five anomalies ((s).3):** FAIR collapse,
Pittsford bow (1.50/2.78/1.52), SPC ±35% bow, the DEPTH-CAL cross-game collapse,
EXP-66 residuals — all one class: trace-interpolated expectation through a curved
projection, structurally wavy interior, amplified per-game by yaw. Factorization
SUPPORTED ((s).1): one shared bow curve x per-game scalar (+ yaw phase), corr 0.776.
Fix path: interim curve+scalar (days) → ray-geometry expectation (durable);
certification set SPC + FAIR-scale-error + Pittsford (Dahua row included).
A measured bug class, not a fifth story.

**VERDICT:** champions unchanged (hn4 + v7). mg_geo and mg_norm vetoed at the
detector tier ((j)), not adopted at the viewport tier (no win); mg_ctrl not adopted
(no viewport win over champion on primary family — untested there tonight; its
Pittsford edge is a data finding, not a promotion case). Detector arc CLOSES per the
07-23 (g) close condition. Day-one order (executed 07-25, fresh): stoppage-HOLD #1,
ray-geometry fix + interim curve/scalar #2, then per branch (q)(b): no channel
revisit before the ruler fix certifies.

**POWER ADDENDUM (07-25, analysis-only on banked dumps — the pre-registered
pattern-4 qualifier):** dual rule at the deciding instruments, 300 reps:
| instrument | structure | Δ=0.05 | Δ=0.10 | Δ=0.15 |
|---|---|---|---|---|
| SPC-18k (detector) | 494 fr / 9 ev | iid 0.24 / block 0.00 | 0.58 / 0.02 | 0.85 / 0.03 |
| PIT-viewport | 640 fr / 142 ev | iid 1.00 / block 0.72 | 1.00 / 0.97 | 1.00 / 1.00 |

**Qualified pattern-4 language:** the detector-tier arm zeros are WEAK nulls —
SPC-18k's 9-event structure cannot detect block effects at any tested magnitude
(passage-clustered misses are invisible to it). The VIEWPORT-tier arm parity is a
POWERED null: no effect ≥0.05 diffuse / ≥0.10 block at ≥97% power. The verdict's
"arms do not separate" claim therefore rests on the viewport tier, which is both
the objective (k) and the powered instrument — the detector tier contributes vetoes
and diagnostics only. Detector-tier event enrichment (more SPC windows/events)
remains the fix if a detector-tier null ever needs to carry weight alone.

**PARKED (surfaced tonight, no pre-statement, no action):** (i) mg-arms-vs-champion
Pittsford gap suggests a Dahua-refresh retrain of the product detector — parked for
the day-one roadmap discussion; (ii) mg_norm's suggestive viewport edge over ctrl
(28v22) — parked pending seed-2 noise band; (iii) 4070 as eval-dump node (stage
eval-game clips ~35 GB) — ops line in CURRENT STATE.

---

## EXP-BALL-71: eval_detector's FIRST-WINDOW span trap — the hn4 "Fairport anchor" scored 4/208 GT (stale early labels, 20 m off); and SPC evals have been using 134 of 1,785 labeled rows all along (2026-07-23)

**What happened:** the first Fairport anchor run returned ceiling 0.0 on 4 GT. Root cause:
`eval_detector` spans `[min(GT), min(GT)+max_frames]` (eval_detector.py:220-223). Fairport's
labels are whole-game folded (208 ball GT over frames 1,169–94,392; densest 6,000-frame
window = 47,640–53,640 with 175 GT); the default kept the 4 stragglers at the front. The
"result" was an INSTRUMENT failure — neither pre-stated anchor branch applies; anchors
re-running with `--span-lo 47640 --span-hi 53640` (Phase 2 chain's Fairport evals fixed the
same way).

**Protocol:** the default is NOT changed (SPC's historical numbers are first-window
instruments; changing the window breaks every anchor comparison). Instead **every eval on a
new game states its span explicitly**, chosen as the densest GT window (`fair_span.py`).

**Latent discovery — SPC has 1,785 labeled rows; the benchmark uses 134.** The frozen
first-window instrument is kept for continuity, but a SECOND instrument (densest/multi-window
SPC spans) can multiply eval event counts several-fold for ZERO new clicks — directly
attacking the 7-far/5-near-event starvation (EXP-BALL-70) before any new labeling. Queued
under eval enrichment.

**[ADDENDUM, same-day — the full anatomy]**
- **SPC full pool: 1,351 ball GT (1,785 was rows incl. meta/not-visible), 119 events** —
  10.8× the frozen window's 11. **Provenance is NOT protocol-uniform**: the pool mixes
  NORMAL (spc_normal1, seg spans), HARD-adversarial (clip1-5, hard, hard_review), and
  AGREEMENT-easy (agree/true_agree/dynamic_agree spans, 240 rows) sampling. → SPC-full is
  biased as an ABSOLUTE instrument; valid for PAIRED A-vs-B reads (same frames, both arms),
  with strata reportable by set name.
- **IRON is the best event instrument in the fleet: 576 ball GT, 264 full-pool events**;
  its historical evals were ALSO first-window truncated (88 GT / 20 events).
- **Span audit of the 13 fullgame-dump games: CLEAN** (99.5–100% GT coverage) — EXP-BALL-69's
  geometry-insensitivity numbers stand as measured.
- **Declared instrument registry (suffix mandatory, pre-declared per result, never chosen
  after seeing both):** SPC-134 (continuity) · SPC-18k@5473 (905 GT/37 ev) · IRON-18k@1501
  (222 GT/62 ev) · FAIR-6k@47640 (175 GT) · Pittsford-human. Phase 2 verdict pre-declares
  ALL of these; ~+4–5 h eval GPU accepted (labels-over-GPU exchange rate).
- **Re-reads of 67/68/70 on the wide instruments are NOT zero-GPU** (cached dumps only
  contain the 134-window candidates): requires 18k-window re-dumps of the gating checkpoints
  (ctrl, diff5, safe_ctrl, safe_geo ≈ 1.5 h each). Scheduled behind the Phase 2 chain —
  closed-stays-closed verification this week.

**[FAIRPORT ANCHOR RESOLUTION, 07-23 12:40 — pre-stated branch 1 fires]** Span-fixed
anchors on FAIR-6k@47640 (175 GT): hn4 ceiling 0.983 / argmax 0.726; ctrl_cur 0.971/0.663 —
**at-or-above SPC level → the self-leak behaves as modeled → proceed unchanged.** The
MAGNITUDE of the gap vs SPC-134 (argmax 0.73 vs 0.34) is NOT interpretable as difficulty:
it mixes self-leak inflation with strata composition (SPC-134 is HARD-dominated — 102/134
rows are hard-sampled — while the FAIR-6k window is span/normal-sampled). Anchors remain
context only; Phase 2 drops are computed vs each checkpoint's own SPC number per the
pinned denominator rule. (Curiosity flagged: hn4's DEPTH-CAL argmax collapses on Fairport
[NEAR 0.0] — depth calibration is game-specific; raw argmax is the diagnostic.)

---

## EXP-BALL-70: RETROACTIVE verdict audit — every closed call since EXP-BALL-46 against its metric's event-bootstrap CI (18 cached SPC dumps, zero GPU) (2026-07-23)

**Why (Mark):** prevents superseded argmax gaps being cited as measurements later. Full CI
table: `audit_ci_table.py` output (far-ceil/far-arg/near-ceil/near-arg, 95% event-bootstrap,
gap=64). SPC instrument capacity: 7-8 far events, 4-5 near events.

**Verdict classification:**

| verdict | deciding metric | audit basis |
|---|---|---|
| hn4 champion (46-era) | far-ceiling 0.965[0.85,1.00] | **stands on ceiling** |
| 58: σ5 REJECTED | 3 reads incl. ceiling 0.913 vs 0.965 (CIs overlap) | stands on **direction across three reads**; no single read resolvable |
| 59: diff5 ordering-worse | ceiling tie + argmax 0.122 vs 0.261 | ceiling-parity **stands**; argmax gap **never resolvable** (68-addendum event p=0.55) |
| 61: ph1v2 "costs nothing" | ceiling 0.957 vs 0.965 | ceiling claim **stands** — BUT far-argmax 0.104[0.02,0.15] vs ctrl 0.261[0.16,0.43] is the **only CI-SEPARATED pair in the table**: v2 person-cotraining damaged far ORDERING. Flag for any future ph1 revival. |
| 62: our viewport crushes the app's framing | 0.683 vs 0.050 R15m | **stands, effect >> any band** |
| 63: stab opt-in | all pairs overlap | "no-harm" **stands on ceiling-parity**; stab-lean was **never resolvable** |
| 64/65: selector fd/db closed | product-chain R15m halvings | stands on **large-delta direction**; CIs not yet computed at selector layer (future) |
| 67: gray3geo seesaw | argmax CIs overlap | **downgraded same-day** (CI addendum) to suggestive |
| 68: encodings CLOSED | event-level flips | **stands on direction** (explicitly not significance) |
| 51/52/53 | — | VOID by store confound (55); excluded |

**Rule going forward (G1 redefinition, DECISIONS):** gate on ceiling + viewport capture;
argmax is directional color — never gate on a metric whose CI floor exceeds the effect size
under study.

---

## EXP-BALL-69: empirical test of the geometry descriptor (13 cached dump games, zero GPU) — plain detector is geometry-INSENSITIVE within the interpolation zone; the cache has NO generalization-zone points at all (2026-07-23)

**Question (Mark):** does the champion detector's per-game far-ceiling/argmax correlate with
descriptor distance-to-nearest-training-game? Real r → stratified verdict validated + the
descriptor becomes a training-set planning tool. Absent → Phase 2's novel-geometry rows read
as a geo-channel-specific test only.

**Result (n≥20-GT rows only; n=0 far rows initially poisoned the correlation and were cut):**
far-ceiling r=+0.20/+0.10 (n=8), far-argmax r=−0.53/−0.62 (n=8, WRONG direction, within noise
at this n), near ~0 (n=13). **But the decisive observation is RANGE RESTRICTION: every cached
dump game sits at d=0.00–1.05 — the interpolation zone.** The generalization zone (d>2, where
every customer deployment lives) has zero measured points in the entire cache.

**Conclusion:** (i) within interpolation, plain-detector performance is geometry-insensitive —
Phase 2's novel-geometry rows are a geo-channel-specific read, not a general geometry effect;
(ii) the stratified protocol could not be validated OR refuted from cache — Phase 2's Dahua/
holdout evals are the first-ever generalization-zone datapoints; (iii) the descriptor's
planning value rests on the EXP-BALL-66 physics, pending those points.
Script: `G:\ballresearch\geodet\descriptor_validation.py`.

---

## EXP-BALL-68 [CORRECTED same-day]: PAIRED read of the encoding factorial — at EVENT level everything is noise (diff5 "p=0.004" was frame-inflation); nothing leans positive → ENCODINGS CLOSED on direction (2026-07-23)

**CORRECTION (Mark): flips are NOT independent trials.** Misses arrive in passages (the near
autopsy: 11 misses = one 3.6 s sequence), so the frame-level sign test inflates n. Clustering
same-direction flips within 64 source-frames into EVENTS (32/128 as sensitivity):

| pair | frame-level p | events A / B (gap 64) | EVENT p (32 / 64 / 128) |
|---|---|---|---|
| diff5 vs ctrl | 0.004 (inflated) | 4 / 7 | 0.096 / **0.549** / 0.508 |
| df3 vs ctrl | 0.169 | 6 / 9 | 0.167 / 0.607 / 1.000 |
| ctrl_stab vs ctrl_cur | 0.150 | 7 / 5 | 0.332 / 0.774 / 0.754 |
| diff5_stab vs ctrl_stab | 0.581 | 4 / 4 | 1.000 / 1.000 / 1.000 |

diff5's "22 flips" were ~7 passages. **Nothing is significant at event level in either
direction; direction remains uniformly not-positive for encodings** → the CLOSED decision
stands on direction + zero evidence of benefit, not on a significance claim. **Protocol from
now on: EVENT-level sign test (gap=64 primary) is the mandatory read for small-delta
comparisons**; frame-level p is recorded only as the inflated diagnostic. Original
frame-level text below retained for the record.

## EXP-BALL-68 [original, superseded]: PAIRED per-frame read of the encoding factorial (cached SPC dumps) — diff5 is SIGNIFICANTLY worse (p=0.004), nothing leans positive → ENCODINGS CLOSED (2026-07-23)

**Method (Mark's protocol):** single-seed argmax deltas inside the ±0.078 seed band prove
nothing; instead, per-GT-frame paired argmax on the CACHED SPC dumps (134 GT, same frames,
same GT, zero GPU): which frames flip between arms? A real effect concentrates flips one way;
seed noise scatters them. Two-sided sign test on the flip counts.

| pair | argmax A / B | flips A-only / B-only (far) | sign p |
|---|---|---|---|
| diff5 vs ctrl (v2 store) | 0.231 / 0.351 | 6 (5) / **22 (21)** | **0.004** |
| df3 vs ctrl (v2 store) | 0.291 / 0.351 | 9 (8) / 17 (14) | 0.169 |
| ctrl_stab vs ctrl_cur | 0.321 / 0.254 | 20 (19) / 11 (10) | 0.150 |
| diff5_stab vs ctrl_stab | 0.343 / 0.321 | 8 (7) / 5 (5) | 0.581 |

**Verdict:** diff5's far-ordering damage is REAL (22 far frames the control gets that diff5
loses, p=0.004) — stronger than EXP-BALL-59's "worse within noise" phrasing. df3 leans the
same direction unresolved; the stabilized twin round is pure noise; stab-vs-cur still leans
stab on far without clearing noise (EXP-BALL-63's opt-in stance unchanged). **No second seed
needed: nothing is ambiguous in a direction worth funding.** → DECISIONS: encodings CLOSED.
Reader: `G:\ballresearch\geodet\paired_read2.py` (reusable for any dump pair — this is the
required read protocol before concluding from small SPC deltas).

---

## EXP-BALL-67 [CI ADDENDUM 2026-07-23 PM]: the "seesaw" is SUGGESTIVE, not established — event-bootstrap 95% CIs OVERLAP (SPC = 7 far / 5 near events as an instrument)

Event-bootstrap CIs (gap=64, B=2000; eval-sampling noise, `loo_nn_and_bootstrap.py`):
near-argmax ctrl 0.368 CI[0.00,0.60] vs geo 0.684 CI[0.20,0.80]; far-argmax ctrl 0.391
CI[0.07,0.46] vs geo 0.252 CI[0.12,0.36] — **all overlapping**. SPC's 134 GT collapse to just
7 far + 5 near EVENTS; it cannot resolve effects smaller than ~±0.2–0.3 argmax. The paired
per-frame flip DIRECTIONS still lean seesaw, so the conclusion is downgraded to: *the channel
is consumed and plausibly acts as a position prior single-rig* — the seed-2 replicate
(queued on FORTNITE-OP) and richer eval games decide. The "never ship single-rig gray3geo"
guard stays (cheap, and the direction is one-sided). Protocol: every reported argmax/ceiling
now carries its event-bootstrap CI alongside the seed band (different noise sources).

## EXP-BALL-67 [original]: gray3geo SAFETY pair (single-rig) — the geometry channel is NOT inert: identical val recall, but on held-out SPC it acts as a NEAR-position prior (near-argmax 0.368→0.684, far 0.391→0.252). Single-rig training must never ship it (2026-07-23)

**Question (Phase 1 gate of the geometry-conditioned detector plan):** does adding the
expected-ball-size channel (`gray3geo`) change anything when trained on SINGLE-RIG data?
Prediction: no — within one camera, band-y already encodes depth, so the channel is ~redundant.

**Method:** TWIN 5-game Reolink subset stores (`geodet/crops_safe_{ctrl,geo}` — identical
crop-store-builder invocation ± `--geo-channel` (builder removed from the repository; private archive); deterministic label selection gave
byte-equal sample counts, 16,173/9,513 pos), twin hn4-recipe trains (base 24, 40 ep) on the
1060, paired SPC held-out eval (134 GT, 1,501 frames, eval_tag recipe). No human crops / no
mined negatives in either cell (twins stay twins), so ABSOLUTE numbers are subset-scale —
only the pairing is meaningful.

**Result:**

| SPC (paired) | ctrl | geo | Δ |
|---|---|---|---|
| best_val_recall (health only) | 0.388 | 0.388 | 0 — **looks inert at train time** |
| candidate ceiling ALL | 0.978 | 0.978 | 0 |
| ceiling NEAR / FAR | 1.0 / 0.974 | 0.947 / 0.983 | −1 near ball / +0.009 |
| score-argmax ALL | 0.388 | 0.313 | −0.075 |
| **score-argmax NEAR** | 0.368 | **0.684** | **+0.316** |
| **score-argmax FAR** | 0.391 | **0.252** | **−0.139** |
| a3 vmax30 +kal ALL | 0.470 | 0.291 | −0.179 |

**Conclusion — the channel is CONSUMED, and single-rig it learns the WRONG thing.** The
detection SET is preserved (ceilings ~equal) but the score ORDERING shifts hard toward near:
the same near↔far seesaw signature as the selector's field_depth (EXP-BALL-64/65). Mechanism:
with one camera geometry, the channel is ~identical in every game — it degenerates into an
absolute POSITION feature (a y-coordinate proxy), so the net learns the label-density position
bias instead of a size-consistency invariant. This is exactly the failure mode predicted for
single-rig training, now measured. Two load-bearing consequences:
1. **gray3geo must NEVER be trained single-rig** (guard thought: the trainer could warn when a
   geo store spans one camera family).
2. Phase 1's actual question — "is the channel plumbed correctly and does the net use it?" —
   is answered YES emphatically. Whether MULTI-geometry data turns it from a position prior
   into a camera-invariant size reference is precisely Phase 2's decisive experiment; this
   result neither validates nor kills that thesis. (Promotion bar stays the product VIEWPORT
   vs the app's framing, not these tracker diagnostics.)

Artifacts: `G:\ballresearch\geodet\{gate_sweep.log, dump_{ctrl,geo}.log, runs/safe_{ctrl,geo}}`;
chain scripts alongside. Val-recall identity (0.388=0.388) vs SPC divergence is also a fresh
data point for EXP-BALL-54's "val-crop recall is a health signal only" rule.

---

## EXP-BALL-66: camera↔field geometry — the OPTICS are near-deterministic (r≈0.9) but per-game hyperparameters don't correlate with them; fd+db is NOT a net win pooled over 13 games (2026-07-21/22)

Three linked results that close the selector geometry arc (64/65) and open the detector one.

**(a) fd+db multi-game addendum to EXP-BALL-64/65 — the 2-game story didn't survive 13 games.**
fd+db0.4 vs v7 on ALL 13 games with fullgame dumps + ball_labels GT (training-leaked for BOTH
models equally, so the head-to-head is fair), product chain:

| pooled (13 games) | NEAR | FAR |
|---|---|---|
| v7 (champion) | 1040/1327 = 0.784 | 800/1206 = **0.663** |
| fd+db0.4 | 1062/1327 = **0.800** | 759/1206 = 0.629 |

NEAR +0.016 / FAR −0.034 pooled = net slightly negative. The SPC/Iron held-out win was real but
came from games with little far to lose. **v7's near/far operating point is ~Pareto-optimal:
near/far REBALANCING is zero-sum without NEW information.** (Per-game table:
`G:\ballresearch\selector\geo_corr.log` + eval scripts in `G:\ballresearch\selector\`.)

**(b) Geometry↔hyperparameter correlation (Mark: "does best db scale with polygon size/position?")
— NO usable law.** Per-game best depth-balance (argmax over v7/db0.2..0.5, 13 games) vs polygon
geometry: all |r| ≤ 0.23 (height +0.23, far-width +0.23, foreshorten +0.21). best_db is scattered
(5 games want v7, 4 want db0.3, rest split). The db0.4 *near-gain* does track field POSITION in
frame (near_y +0.51, bottom-gap −0.51, center_y +0.48) — Mark's "closer camera → bigger near
balls" direction — but n=13 and the far-loss offsets it. **A training knob 3 stages downstream of
the physics is the wrong place to look for the physics.**

**(c) Direct optics (the right target) — apparent ball size IS the polygon, nearly deterministically.**
Across 63 games (every game.json with a valid 10-pt polygon), `expected_ball_diameter_px` at the
near/mid/far touchline vs polygon shape:

| relationship | r |
|---|---|
| near-ball px ↔ near-touchline pixel width | **+0.92** |
| near-ball px ↔ near-line height in frame (near_y) | **+0.90** |
| near-ball px ↔ foreground below field (bottom-gap) | **−0.90** |
| near/far size ratio ↔ 1/foreshortening | **+0.87** |

Near ball ≈ **3.5×** the far ball in every game (perspective), and the fleet splits into two
geometry families: **Dahua** (field ~half frame width, near ball ≈9–10 px) vs **Reolink** (~full
frame, ≈14–15 px) — a real ~1.5× cross-camera spread that no current detector input encodes
(crops are dewarped band pixels: band-y encodes depth *within* a camera, nothing encodes it
*across* cameras). Bonus finding: 4 stored 2024 polygons were geometrically INVERTED (near/far
swapped or raw-vs-corrected rotation space) — triggered the polygon-store cleanup (see
DECISIONS 2026-07-22).

**Conclusion / direction:** the physics is exact and computable per game
(`world_geometry.expected_ball_diameter_px`); the selector can't use it (64/65: rebalancing is
zero-sum); the detector currently trains on essentially ONE geometry (`SET_POLYGONS` →
DEFAULT_POLY_0527) so a geometry input has nothing to learn from. → **Geometry-conditioned
detector plan** (branch `feat/geometry-conditioned-detector`): expected-size input channel,
multi-geometry crop store (Dahua = labels from a reference model).
**Promotion gate = the PRODUCT VIEWPORT vs the app's framing on frozen benchmark GT v1 (match-or-beat, no
swing regression) + the same viewport comparison on a held-out Dahua game** — detector metrics
(Spencerport ceiling-far, near no-regress) are intermediate diagnostics only (Mark, 2026-07-22;
the EXP-BALL-62 lesson).
Aerial thesis: apparent size is aerial-robust while ground-plane position is aerial-fooled — a
size-reference channel lets the net learn "bigger than ground-expected here = airborne ball".

---

## EXP-BALL-65: field_depth as a selector feature (Mark's "geometry as input") — REVERTED; it suppresses near; near is a TRACKER problem, not a selector one (2026-07-21)

**Hypothesis (Mark):** condition the selector on true field position instead of correcting for
camera geometry after the fact — add `field_depth` = `world_y/field_width` (homography, 0=near..
1=far), the camera-invariant near/far axis (apparent-size `depth` bakes in frame resolution +
camera placement; a far camera makes near balls small). Implemented APPEND-ONLY (feature #15 at
the end; `load_selector` pads older nets' `keep` with False → v7 loads unchanged, product numbers
byte-identical) so it couldn't break the champion. field_depth values verified sane (range [0,1],
median 0.66, no NaN, ~23% at the far-touchline clip).

**Result (clean A/B, 14 games + v7 labels, field_depth OFF vs ON, SPC product chain):**

| SPC | near R15m | far R15m |
|---|---|---|
| v7 (champion) | 0.316 | 0.722 |
| v8 field_depth OFF | 0.316 | 0.174* |
| v8 field_depth ON | **0.158** | 0.713 |

**field_depth TRADED near AWAY** (0.316→0.158) for far — the opposite of the goal. Mechanism: the
labels from a reference model are position-biased (near gold is rare, the reference labels are noisier
near), so an explicit field-position input lets the small net LEARN that bias and suppress near
candidates. (The far "recovery" 0.174→0.713 is confounded — the OFF baseline's 0.174 was itself
the broken-baseline pnone collapse, EXP-BALL-64.) **REVERTED** from FEATURE_NAMES (the append-only
+ keep-padding backward-compat machinery in `load_selector` stays for future features).

**The load-bearing conclusion:** this is the THIRD selector-side near attempt to fail (σ was the
detector; depth-balance traded far; field_depth trades near). **Near is a TRACKER-DYNAMICS problem,
not a selector one** — consistent with the near-autopsy (fast near ball → Viterbi takes the
miss-state and the Kalman coasts away; 11/19 near misses were the miss-state over a rank-1 near
ball). The next near lever is the tracker's near-ball miss-state cost / transition model, NOT the
selector features. Selector reasoning (camera-invariance) was correct; the empirical answer is that
the selector isn't where near breaks.

*OFF baseline far 0.174 is the broken-baseline pnone collapse (14 of v7's 15 games); the faithful
15-game baseline (v8base) is training to establish a clean reference.

## EXP-BALL-64: selector depth-balance (v8) — near recovers but TRADES far; camera-invariance matters; v8 doesn't reproduce v7 → NOT promoted (2026-07-21)

**Hypothesis (from the near-autopsy, EXP near 2026-07-20):** the selector is UNDER-confident on
near-camera balls (near gold is scarce), so up-weighting near training samples by inverse
field-depth frequency lifts near without hurting far.

**Method:** the selector trainer with `--depth-balance` (new knob; trainer removed from the repository, private archive) on 14 training games' v7 labels, held-out
spc+iron. Three banding iterations, each committed — the arc is the finding:
1. global apparent-diameter bands → **no-op** (quantile bands are equal-count by construction);
2. per-game apparent-diameter (Mark: apparent size depends on polygon+frame-size, conflates cameras);
3. **camera-invariant FIELD DEPTH** (Mark: camera isn't fixed — a far camera makes near balls small):
   `world_y/field_width` from each game's homography, 0=near..1=far. Band counts confirmed near is
   genuinely the sparse band (near 6679 vs far 21864, 3.3x) in camera-invariant space.

**Result (field-depth, product chain w/ learned pnone, SPC held-out):**

| SPC | learned-argmax near | product near R15m | product far R15m |
|---|---|---|---|
| v7 (champion) | 0.30* | 0.316 | **0.722** |
| v8 db0 (baseline retrain) | 0.30 | 0.316 | **0.174** |
| v8 db1.0 (field-depth) | **0.389** | **0.474** | 0.530 |

Depth-balance WORKS as a lever: within the v8 pipeline it lifts near 0.316→0.474 AND rescues far
0.174→0.530 (better pnone calibration). Iron near 0.438→0.625. **BUT vs the champion it TRADES:
near +0.158, far −0.192 — not a free win.** And critically **my v8 BASELINE does not reproduce v7**
(far 0.174 vs 0.722 through the tracker; per-frame learned-argmax far is healthy 0.373, so the net
is fine — its `pnone`/miss-state calibration is off). Cause (verified 2026-07-21 after preserving
v7's recipe, now in the private archive): v8 trained on 14 of v7's 15 games (pittsford0507
dump cleared) + the selector's seed/val-split→temperature→`pnone` sensitivity; NOT dump staleness
(dumps predate the labels). **Decision: v7 stays champion; v8 NOT promoted. v8 differed
from v7 in training set (14 vs 15 games) and in calibration.**

**Deeper finding:** even v7's product NEAR is only 0.316 (raw tracker w=1.0 miss=0.9 was 0.067) —
the near ball is a TRACKER-DYNAMICS problem (fast near ball, Viterbi miss-state coasts away; the
autopsy's 11/19 near misses were the miss-state), not purely selector confidence. Selector
reweighting helps but can't fully fix it. Next direction (Mark 2026-07-21): make the model
**geometry-conditioned** — feed camera-invariant field position (polygon-derived) as an INPUT
FEATURE, not just a balancing weight, so near/far is a learned, camera-adaptive concept.
The `--depth-balance` knob + camera-invariant field-depth code stay as validated infrastructure.

*v7 learned-argmax near from EXP-BALL-44 protocol; product numbers this entry.

---

## EXP-BALL-63: STABILIZATION PAIR VERDICT — ceiling-neutral, ordering leans stab (within noise); refreshed data sets a NEW best ceiling (2026-07-20)

The decisive pair: hm_ctrl_cur vs hm_ctrl_stab — same seed (123), same recipe (gray3, full-40,
no patience), same-day stores with IDENTICAL positives (EXP-BALL-60), differing ONLY in
`--stabilize` decode. Held-out Spencerport (134 GT):

| SPC | ctrl_cur (raw) | ctrl_stab (stabilized) |
|---|---|---|
| CEILING far R15m | **0.974** | 0.965 |
| CEILING all / med | 0.978 / 2.2 m | 0.970 / **1.5 m** |
| rank-1 far | 0.11 | **0.22** |
| score-argmax far | 0.165 | **0.243** |
| DEPTH-CAL argmax far | 0.322 | **0.339** |

**Verdict: stabilized training data is ceiling-NEUTRAL (delta = 1 ball) with a consistent lean
toward better far ordering and tighter candidate precision — every ordering metric favors stab,
but each individually sits inside the argmax variance band (±0.078). Decision: `--stabilize`
stays opt-in for training; not mandated.** The remaining stabilization stakes: (a) deploy-time
gust tail (A/B #2, awaiting the seg7/seg11 gust GT), (b) the diff5 x stabilization interaction
(diff5_stab/diff5_cur twins running) — jitter-freed diffs were the encoding's surviving hope.

**Side finding: ctrl_cur's 0.974 ceiling-far is the NEW BEST** (hn4 0.965) — the data REFRESH
alone (the reference labels changed since v2, plus the repaired 05.10 segments) buys ~1 ball.
The champion recipe on current data beats the frozen champion artifact. Also: ctrl_stab's
full-40 gates-off tracker row collapsed like the patience runs — the "patience causes flat
scores" theory (EXP-BALL-61) is WRONG; eval_tag's gates-off protocol + the research tracker
simply can't hold a track, for any checkpoint. Selection quality is measured by the product
chain / viewport benchmark (EXP-BALL-62), not that row.

## EXP-BALL-62: the PRODUCT chain was the untapped measurement, not temporal coherence — viewport benchmark + swing metric + viewport labeling (2026-07-19)

Mark: temporal coherence is THE feature of a game ball — why untapped? Investigation: it wasn't.
The product stack (learned listwise selector v7 -> Viterbi ``rerank`` with physics transitions,
miss state, aerial bridge, OOB pin -> Kalman RTS -> planner) already implements it; the CAMPAIGN
was measuring the old research tracker (``track_ball``) instead. Full-chain replay on cached dumps,
scored on Mark's bar (planned viewport vs the app viewport on GT frames, capture = ball inside the
view):

| GT frames | OUR capture | App viewport capture | ref-missed frames -> OUR capture |
|---|---|---|---|
| Spencerport clip (hn4 cands, 134 GT, adversarial for the reference) | 0.724 (med 96 px) | 0.060 | 126 -> **0.730** |
| WHOLE windy Fairport (hn2 cands, 206 GT) | **0.971** | 0.243 | 156 -> **0.962** |

Remaining visible gaps: NEAR+MED on the hard clip (0.42, n=19) and the last ~27% of ref-missed far.
**Swing metric** (round-trip pan whips of the planned path): whips are RARE (1-2/game); the dominant
divergence mode is sustained aim difference vs the app's framing (42-54% of runtime) and GT sides with US
87:6 / 101:16 during it. New tooling (committed): swing/divergence segment finder,
``build_viewport_label_queue`` + ``viewport-label.html`` (label the EXPECTED RENDERED OUTPUT:
focal point + view width, scrubbable padded segments, interpolation for airborne spans) — Mark's
viewport labels become the product benchmark for all selector/planner changes.

## EXP-BALL-61: ph1v2 — person co-training costs the ball channel nothing; tracker-collapse PATTERN across the early-stopped re-runs (2026-07-19)

ph1v2 (out_ch=2, person sidecar, v2 store, early-stop ep23 best@13): ceiling-far **0.957**
(hn4/ctrl 0.965, -1 ball = noise) — the person head is free. Near-band best-in-family (rank-1
0.74, argmax-near 0.947); far ordering weak (argmax 0.104). PATTERN: all three patience-10
re-runs (diff5, sig50, ph1v2) collapse the eval's built-in tracker while full-40 ctrl did not —
best.pt selection on the discredited val-crop proxy favors flat score fields. **Protocol going
forward: full-40, no patience (as the ctrl_stab/ctrl_cur pair runs).** ph1v2's real payoff is the
person CHANNEL as a selector feature (candidate-on-person penalty) — next selector experiment,
scored on the viewport benchmark.

## EXP-BALL-60: the v2 twin is UNREPRODUCIBLE — label drift, hidden 4x human upweighting, archive corruption; pivot to the stab/cur PAIR design (2026-07-19)

Building `crops_reolink_stab` as a "v2 twin" (same 15 games via the new `--games` pin, same
recipe, `--stabilize`) surfaced four buried facts:

1. **Reference-label drift:** per-game reference-crop filename overlap with v2 is only **15-35%**
   (every game) — the reference labels changed since v2 was frozen (2026-07-01). v2's exact
   labels cannot be re-selected from today's inputs; any "same recipe" rebuild is a data refresh.
2. **v2's human crops are 4x-duplicated:** 6,104 human rows = 1,526 unique files, each EXACTLY 4
   rows — the historical store took ~4 append-mode `build_human_crops` passes. hn4/ctrl trained
   with human crops silently upweighted 4x. Part of the de-facto recipe nobody knew about.
3. **GT-neg drift:** stab's `--use-gt` mining produced 480 negs vs v2's 480 with **zero filename
   overlap** — the human-GT frame population has grown/changed since the hn4-era mining.
4. **Archive corruption (REPAIRED):** five 05.10 Upper 90 segments on F: are corrupt mid-file
   (CPU and NVDEC both die at frame ~1949; v2-era build read them fine → degradation since
   early July). Restored from the original D: recording dir (corrupt copies kept as `*.corrupt`).
   First attempt misattributed this to NVDEC session contention from a concurrent decoder — a
   60-frame solo probe "passed"; the deep probe found the truth. Same-day lesson as the wind
   sampling: shallow probes lie.

**Decision — pair design:** stabilization is isolated by TWO stores built from today's inputs by
the same deterministic pipeline, differing ONLY in `--stabilize`: `crops_reolink_stab` (built;
05.10 patched post-repair) vs `crops_reolink_cur` (chain running). `hm_ctrl_stab` vs `hm_ctrl_cur`
(gray3, full-40, no patience, seed 123) is the decisive comparison; hn4 anchors by recipe through
ctrl_cur. The v2-replication attempt (row-level human de-dup/re-dup etc.) was abandoned as
unfalsifiable archaeology.

**Pair symmetry, measured (stab v4 `7cdb9528` 83,924 vs cur v3 `4de2df29` 83,928):** positives
46,771/46,774 IDENTICAL (3 edge-of-crop casualties of the shift correction); human 3,913/3,914;
GT-neg frames 480/480 = 100%; background negatives 74% shared (the stabilized label coords nudge
the rng acceptance stream — sampling policy identical, specific patches differ; inherent to the
treatment and the least identity-sensitive row class). The pair premise holds where it matters.

## EXP-BALL-59: diff5 verdict — ceiling matches hn4 EXACTLY, far score-ordering WORSE; encodings don't pay on clean data (2026-07-19)

**hm_diff5** (5-ch signed-diff prelude, warm-started from the rescued ep8 ckpt, early-stop ep18
best@8, v2 store) — official eval + sweep on the Spencerport G1 clip (134 GT):

| SPC 134 GT (same rows) | ctrl (gray3) | diff5 | sig50 |
|---|---|---|---|
| CEILING far R15m | 0.965 | **0.965** | 0.913 |
| score-argmax far | 0.261 | 0.122 | ~0.12 (local 0.235) |
| DEPTH-CAL argmax far | 0.357 | 0.383 | — |
| best far config (a0.3 σ8 vmax3.5) | **0.861** | 0.443 | — |

The signed-diff channels PRESERVE detection (ceiling identical to the digit) but degrade far
score-calibration — under every comparable selection row ctrl wins. **On clean (unstabilized) data
the encoding thesis fails**; its surviving motivation is jitter-sensitivity — exactly what the
stab/cur twin round isolates. Caveats: warm-start + patience-10 (best.pt chosen by the discredited
val-crop proxy) vs ctrl's full-40; single seed.

## EXP-BALL-58: sig50 (σ=5) REJECTED on three readings — σ=4 confirmed; laptop DirectML eval path certified (2026-07-19)

**σ probe UP** (Mark's sign correction of the brief; σ-down sweep was void per EXP-BALL-50).
`hm_sig50` = hn4 recipe at σ=5.0, v2 store, early-stop ep18 (best@8). Three independent reads:
(1) LOCAL laptop stride-4 eval: ceiling-far **0.948** (hn4 0.965), argmax far 0.235;
(2) OFFICIAL server eval: ceiling-far **0.913**; (3) the built-in tracker COLLAPSES (far R15m
0.009, median 87 m) — σ=5's broader/flatter targets produce a score field track_ball cannot use.
**σ=4 stays the operating point; σ direction is closed both ways.**

**Laptop eval path certified:** hn2 re-run locally (Iris Xe DirectML, ONNX export, product
inference path, stride 4) reproduces the server anchors TO THE DIGIT (ceiling ALL 0.955 / far
0.948; argmax ALL 0.351), ±1 ball on band splits. Local evals are now bankable (~8.5 s/frame —
also re-confirming the iGPU product-floor problem). Mark's phase-union trick (stride-8 phase-0 ∪
phase-4 ≡ stride-4, valid because per-frame inference depends only on its own 3-frame history)
halved the second model's cost.

## EXP-BALL-57: wind sway MEASURED — episodic 10-13px roll gusts, 5-60px cumulative excursions, and ~6x mask-clipping on windy games; band-alignment experiment APPROVED (2026-07-18)

**Trigger:** Mark — would feat/camera-stabilization help the detection experiments? First pass
(300 consecutive mid-segment frames, center patch) said no: sub-pixel sway on calm AND windy games.
**Mark rejected it (correctly): gusts are episodic and the effect is cumulative.** Redone properly
on the windy 06.06 Fairport morning game (Mark: camera visibly moving "a foot side to side"):

1. **Audio-guided gust sampling** (loudest second per segment, L/C/R band patches): peak windows hit
   **10-13 px single-frame shifts at the band EDGES** (L 12.8 / R 10.2 vs C 4.2 = mast ROLL — the
   center-patch measure was structurally blind to it). Whole-game exposure (337 windows): 38% of
   moments >2 px, 5.6% >4 px, max 18.2 px — material diff-channel halo contamination.
2. **Cumulative excursion vs segment-start reference** (Mark's point — the polygon/homography are
   fitted ONCE): median 5-6 px, p90 11-18 px, p99 ~50 px, max 62 px; >5 px more than HALF the game,
   >10 px a quarter of it. Every geometry consumer (mask, in-field gates, expected-size, METERS) is
   silently off by the excursion for most of a windy game.
3. **Mask-clipping rate** (does drift actually cost recall?): reference balls outside the static
   far-margin mask = **21.2% windy Fairport vs 3.66% calm Spencerport** (calm baseline = genuine
   aerial/OOB exits; windy figure includes some reference junk but the gap is ~6x). Masked pixels are
   ZEROED before detection — a clipped ball is undetectable by construction, and windy-game TRAINING
   crops may contain zeroed balls with Gaussian targets painted on black (store-quality implication,
   unquantified).

**Decision (delegated by Mark): the experiment is WORTH IT — per-frame band-alignment correction,**
not the full feat/camera-stabilization port: estimate global band shift vs the polygon's reference
frame (phase-correlation, ~ms/frame) and offset the band-crop window before masking/detection.
Method lesson recorded: episodic phenomena need signal-guided sampling (audio→wind) and
edge-sensitive spatial coverage; two consecutive "clean" thin samples were wrong.

**Mark upgraded the scope (2026-07-18): stabilize-first for everything camera-motion-sensitive** —
build the correction into the pipeline (`BandStabilizer` in `iso_warp`, `--stabilize` through
detect/build/mine/eval/dump, all committed), re-run the lever round on stabilized data, run the
store build on the server while FORTNITE-OP works the unstabilized twins.

**A/B #1 result (same-day): hn4 raw vs `--stabilize`, windy Fairport seg8 — 175 human GT, NO
effect at moderate wind.** Candidate ceiling IDENTICAL to the digit (0.954/0.971/0.983 @R5/10/15m);
tracker argmax far 0.310 raw vs 0.293 stab (inside the ±0.078 argmax variance band). Seg8's
excursions (≤17 px vs the 400 px far margin) never push balls out of the mask. Two implications:
(1) the deploy-time geometry benefit concentrates in the extreme tail, not typical wind;
(2) the whole-game 21% reference-track clipping figure was inflated by reference junk + extreme
segments. Side-finding: the app's own framing collapses on the windy span (far R15m 0.063 vs our
0.310) — wind hurts the app's framing far more than our detector→tracker.

**A/B #2 pending — the extreme tail, with real GT (Mark labeling):** gust scan (1 Hz phase-corr
excursion series) found seg16 sits at a SUSTAINED ~50 px displacement from its segment start
(median 50.1, max 92.9) with its first 1300 frames in active second-half play; seg15 gusts to
16 px. Far-label sets built + served: `wind_fair0606_seg16_50px` (163 frames, the decisive set)
and `wind_fair0606_seg15_gusts` (278 frames, displacement-stratified bonus). Once labeled, re-run
both arms over 89200-96418 → ceiling-vs-excursion curve decides whether deploy-time stabilization
ships. Training-data effect (jitter-free stacks for diff encodings) is tested separately by the
`crops_reolink_stab` twin round regardless.

## EXP-BALL-56: size_cont_w with REAL measured sizes — catastrophic collapse; term unusable as implemented (2026-07-18)

**Setup:** EXP-BALL-47 Phase-4 wiring landed (candidates/2: `blob_diameter` in product code;
runtime + dumps emit per-candidate size in source px; ball_select reads both schemas). First live
test: sweep `size_cont_w ∈ {2,4,8}` on the strong physics family against `cands_spc_ctrl.pkl`
(which carries real measured sizes).

**Result:** collapse at every weight — `a0.3 sig8 vmax3.5` goes FAR **0.861 → 0.009** the moment
szc>0 (ALL 0.754 → 0.02–0.07). **Mechanism:** the term charges `w·(act−exp)²` on RAW pixel sizes,
and auto-measured blob diameters are extremely noisy (a far ball flickers ~3→15 px under 0.07 bpp
compression), so every legitimate transition pays a huge penalty and the track freezes onto
statics. EXP-BALL-47's szc=8 coach-rejection was a clean hand-measured case — it does not transfer
to measured sizes.

**Conclusion:** do NOT enable `size_cont_w` in the shipped config. The size PLUMBING stays (sizes
in candidates/2 are cheap and feed selector features/diagnostics); the continuity TERM needs a
noise-robust redesign before retry (ratio/log-scale penalty + Huber/cap, or a smoothed size
estimate). The person-CHANNEL route (ph1v2, training now) is the more promising anti-head lever.
Data: szc rows appended under "##### SPC ctrl szc sweep #####" in sweep_encoding.log.

## EXP-BALL-55 VERDICT (2026-07-18 01:26): CONFOUND CONFIRMED — the control reproduces hn4's ceiling TO THE DIGIT; the lever batch is VOID; plus a new finding: far-argmax has large seed variance

**`hm_ctrl`** (exact hn4 protocol — from-scratch, 40 ep, no patience, same box/venv — on the restored
hn4-era store view, index sha `abb28320dd23cc08`):

| metric (R15m) | ctrl | hn4 (EXP-BALL-46) | batch (51/52/53) |
|---|---|---|---|
| ceiling ALL / FAR / NEAR | **0.970 / 0.965 / 1.0** | 0.970 / 0.965 / 1.0 | 0.93–0.948 far |
| score-argmax NEAR | **0.895** | 0.895 | 0.684–0.895 |
| score-argmax FAR | 0.261 | 0.339 | 0.209–0.270 |

1. **Ceiling and near-argmax reproduce hn4 EXACTLY** → the code path is clean and the in-place store
   mutation (−480 GT negs, +782 corrnegs) fully explains the batch's ceiling cluster.
   **EXP-BALL-51/52/53's lever conclusions are VOID as comparisons vs hn4** — the levers were never
   tested on hn4's data. Re-runs (diff5 / sig50 / ph1v2, all `--index-version 2`) queued on FORTNITE-OP.
2. **NEW FINDING — far-argmax seed variance is large:** identical protocol + identical data produced
   far-argmax 0.261 (ctrl) vs 0.339 (hn4) — a ±0.04–0.08 band from the unseeded draw alone, while
   ceiling-far reproduced to 3 digits. Implication: **single-run far-argmax deltas smaller than ~0.08
   are not interpretable**; ceiling-far is the stable per-run gate metric; argmax comparisons need
   either seeds or replicates. The batch's far-argmax spread (0.209–0.270) vs the hn4/ctrl anchor pair
   (0.261–0.339) overlaps — the levers' far-argmax "regressions" were likely mostly store + noise.
3. **Log hygiene:** the "##### SPC hn4 (baseline)" section in `sweep_encoding.log` is UNRELIABLE —
   its source pkl (`cands_spc_hn4.pkl`) does not exist and its rows duplicate df3's (stale artifact of
   the 07-17 aborted-chain window). hn4's anchor numbers remain EXP-BALL-46's, from `hn4_spc_clip`.
4. **1060 characterization (task follow-up):** batch-1 = 2,465 ms per 1552×2560 tile on the shipped
   hn2 ONNX; **batch>1 is impossible with the current export** (batch dim is static — "Expected: 1").
   If dump turnaround ever matters, re-export with a dynamic batch axis first, then re-measure.

## EXP-BALL-55: the batch's confound FOUND — crops_reolink was MUTATED IN PLACE by the hn5 chain; df3/sig30b/ph1 all trained on hn5's data, not hn4's; CONTROL running (2026-07-17)

**Trigger (Mark):** three unrelated levers landing within 0.009 of each other and below BOTH
baselines is systematic, not scatter — design the control to DISCRIMINATE. Candidate 1 (hn4 was
warm-started) is ELIMINATED: `train_hn4.ps1` shows from-scratch, full 40 ep, no `--resume` (the
external brief's "warm-start lineage" description was wrong). Candidate 2 (patience undertraining)
cannot explain df3, which ran the full 40. Digging further found candidate 3:

**The store hn4 trained on is NOT the store the batch trained on.** `crops_reolink` index snapshots:
- `index.prehn5.json` (hn4's store): 83,459 items, train **77,916** (= hn4's training log exactly),
  480 GT-guarded negs present, **0 hn5 negs**.
- `index.json` (current — what df3/sig30b/ph1/ph1b ALL trained on): the hn5 chain **removed the 480
  GT-guarded negatives and added the 782 hn5 negatives in place** → train 78,218. That is
  hn5's data configuration — the negative set EXP-BALL-46 proved over-suppresses far balls (hn5
  far-argmax 0.148, family worst). Every batch run inherited it silently.

**CONTROL (running, `hm_ctrl`):** exact hn4 protocol — from-scratch, FULL 40 epochs, NO patience,
default σ/encoding, same box/venv, our branch code (default path proven byte-identical) — on a
restored hn4-era store VIEW (`crops_reolink_hn4era`: prehn5 index + junction to the shared crops
dir; all 83,459 files verified present; train=77,916 confirmed at startup). Readout ~07:00 07-18.
Interpretation: ceiling-far ≈0.965 → code path clean, store mutation was the confound, **the whole
lever batch (51/52/53) is VOID** and levers re-run on the hn4-era view; ≈0.93 → confound is
elsewhere (seed/code) — investigate before any re-run.

**Durable fix this mandates (queued):** stores must stop being mutated in place — mining writes a
NEW index version (`index_vN.json`) + the trainer takes an explicit index/version argument, so every
run records which data it saw. The silent-mutation hazard cost this batch ~3 GPU-days.

## EXP-BALL-54: the val-crop proxy INVERTS on this batch — worse than no metric (2026-07-17)

**Finding (Mark: worth its own entry):** across the five-run batch, val-crop recall ordering has NO
positive relationship to held-out quality — it inverts at the extremes:

| run | val proxy | held-out far argmax |
|---|---|---|
| ph1b | **0.410** (best) | 0.270 |
| df3 | 0.403 | **0.209** (worst) |
| ph1 | 0.397 | 0.226 |
| sig30b | 0.379 | 0.235 |
| hn4 | 0.368 (worst) | **0.339** (best) |

This is the third and decisive confirmation of the EXP-BALL-46 lesson ("val-crop recall ≠ held-out
quality") — now with a full anti-correlated table. **Implication: the proxy has been steering
`best.pt` checkpoint selection, the new `--patience` early-stop, and possibly earlier decisions —
an inverted metric is worse than no metric.** (The EXP-BALL-55 store confound may explain part of
this batch's inversion — the proxy val split lives in the same mutated store — but hn4-vs-hn2 era
data already showed the same sign.) Mitigations until a better selector exists: (a) treat val-crop
recall as a TRAINING-HEALTH signal only; (b) patience stays acceptable for wall-clock but
checkpoint SELECTION should prefer late/multiple candidates dumped against held-out (e.g.
`--save-every` + a cheap held-out mini-dump per candidate — queued); (c) never promote on proxy
numbers — G1/G2 only.

## EXP-BALL-53: ph1 person head (out_ch=2, yolo26n sidecar) — G1 FAIL on far; near preserved; val proxy now fully discredited (2026-07-17)

**Hypothesis (EXP-BALL-47 Phase-4 / external brief):** a 22 cm ball ≡ a 22 cm head, so a person-center
channel on the shared backbone is the only context that can separate them; ball channel should stop
firing on heads.

**Method:** person supervision WITHOUT a store rebuild — yolo26n over the STORED gray crops
(vision-calibrated recipe: never upscale + two-scale union @ thr 0.20; naive 1280-letterbox upscaling
detected NOTHING), annotated on FORTNITE-OP's 3060 Ti (79,183 crops, 100% of train covered, 1.85 h).
`--person-sidecar` + masked person loss (λ=0.5), out_ch=2. Two legs: `hm_ph1` (crashed at ep26 when
the box was game-loaded — peak ep20 rescued) and `hm_ph1b` (resumed overnight from ep20, early-stopped
ep25, val 0.410 @ep15 — the family's highest-ever proxy). Both dumped + swept, same protocol.

**Result (R15m, 115 far / 19 near) — the full batch:**

| run | ceiling FAR | argmax FAR | argmax NEAR | val-proxy peak |
|---|---|---|---|---|
| **hn4 (champion)** | **0.965** | **0.339** | 0.895 | 0.368 |
| df3 (EXP-51) | 0.939 | 0.209 | 0.789 | 0.403 |
| sig30b (EXP-52) | 0.93 | 0.235 | 0.842 | 0.379 |
| ph1 (ep20) | 0.93 | 0.226 | **0.895** | 0.397 |
| ph1b (resumed) | 0.93 | 0.270 | 0.684 | 0.410 |

**Conclusion: FAIL on the far gate; the least-bad of the batch.** ph1 ties hn4 on near-argmax (the
person head costs nothing near) and posts the batch-best far ranking (P(rank≤3) 0.42); ph1b's far
argmax 0.270 is the batch best but its near collapsed (0.684) — the extra proxy-val epochs traded
near ranking away. **The val-crop proxy is now fully discredited for model selection:** its ordering
across this batch (0.410 > 0.403 > 0.397 > 0.379 > hn4's 0.368) has NO relationship to held-out
quality (hn4 best, df3 worst). Person-channel value likely lives at the SELECTOR (centroids/size
gate — the original EXP-BALL-47 Phase-4 plan), not in the ball channel itself.

**Open question the whole batch raises — RUN VARIANCE:** every new run (three different single
levers) landed ceiling-far 0.93–0.939, below even hn2's 0.948. Either all three levers coincidentally
cost ceiling, or hn4's 0.965 is partly a favorable unseeded draw. **Next: a seeded/plain hn4-recipe
CONTROL re-run under patience (~6 h) to size run-to-run variance before interpreting any of these
gaps as real** — and before spending on the next lever.

## EXP-BALL-52: sig30b (fixed σ=3, CORRECTED sweep) — G1 FAIL; σ=4 stays champion (2026-07-17)

**Hypothesis (EXP-BALL-49 follow-up):** the ball is ~4–17 px but σ=4 paints a ~16 px target blob;
a sharper fixed σ=3 should stop training the net to fire on head-sized blobs (a "half-measure"
toward dynamic-σ). This redoes the run the σ-precedence footgun voided (EXP-BALL-50) — the first
training where `--sigma` actually took effect.

**Method:** `hm_sig30b` = from-scratch hn4 recipe + `--sigma 3.0` + `--patience 10` (new flag; run
early-stopped at ep33, peak val 0.379 @ep23 — patience saved ~4 h). Same held-out dump + sweep
protocol as df3/hn4.

**Result (R15m, 134 GT: 115 far / 19 near) vs hn4:**

| metric | sig30b | df3 (51) | hn4 | verdict |
|---|---|---|---|---|
| ceiling ALL / FAR | 0.94 / 0.93 | 0.948 / 0.939 | 0.970 / 0.965 | FAIL (far bar .955) |
| score-argmax ALL / FAR / NEAR | 0.321 / **0.235** / 0.842 | 0.291 / 0.209 / 0.789 | 0.418 / **0.339** / 0.895 | FAIL (far bar .32) |
| far rank r1 / P(≤3) / med / absent | 0.18 / 0.35 / 6 / 0.07 | 0.15 / 0.26 / 7 / 0.06 | (hn4 better) | — |

**Conclusion: NEGATIVE.** σ=3 regressed far argmax ~30% relative vs σ=4 (0.339→0.235) and shaved
the ceiling too — sharper targets did NOT sharpen far discrimination; they cost recall across the
board (a 3–4 px far ball may simply need the broader supervisory blob to accumulate gradient).
Both of the brief-driven levers (diff encoding, target sharpness) have now failed the same gate in
the same direction; **the hn4 recipe (gray3, σ=4, GT-guarded hard negatives) remains champion.**
Depth-scaled dynamic-σ (σ≈ball radius: ~1.5 far / ~5 near) is a DIFFERENT claim than fixed σ=3 and
remains runnable after `crops_reolink_dyn` depth completion — but two same-family failures argue
for letting the ph1 person-head result (and its held-out eval, running now) pick the direction
before more σ spend. Data: `cands_spc_sig30b.pkl`, `G:\ballresearch\encoding\{train_sig30b.log,
sweep_encoding.log}` (incl. same-protocol hn4 baseline rows appended by the chain).

## EXP-BALL-51: df3 signed-diff encoding — G1 FAIL; far discrimination REGRESSES vs hn4 (2026-07-16)

**Hypothesis (external brief + Jmot re-analysis):** replacing the two redundant gray history frames
with signed differences `(g_t, g_{t-1}-g_{t-2}, g_t-g_{t-1})` hands layer 1 a pixel-level,
direction-preserving motion signature (a ball moving > its diameter/frame leaves a clean ± lobe
pair), un-stranding the temporal signal and improving ball-vs-distractor discrimination — the thing
hn2/hn4/hn5 hard negatives have been patching.

**Method:** `hm_df3` = from-scratch hn4 recipe (crops_reolink + GT-guarded negs, base 24, 40 ep,
σ=4) + `--input-encoding diff3` (EncodingPrelude, in-graph — see the exp/detector-diff-encoding
branch). Val-crop peak 0.403 @ep17 (best in family on the weak proxy; new bests at eps 1,2,3,4,8,17
— gaps 1,1,1,4,9 — then 23 dry epochs; loss still falling = crop memorization). Dump + sweep on the
held-out Spencerport clip (134 GT: 115 far / 19 near), frame-aligned with the hn4 protocol.

**Result (R15m) vs hn4 (EXP-BALL-46):**

| metric | df3 | hn4 | verdict |
|---|---|---|---|
| ceiling ALL / FAR / NEAR | 0.948 / 0.939 / 1.0 | 0.970 / 0.965 / 1.0 | FAIL (bar: far ≥ .955) |
| score-argmax ALL / FAR / NEAR | 0.291 / **0.209** / 0.789 | 0.418 / **0.339** / 0.895 | FAIL (bar: far ≥ .32) |
| far rank: r1 / P(≤3) / med-rank / absent | 0.15 / 0.26 / 7 / 0.06 | (hn4 better across) | — |

**Conclusion: NEGATIVE, both gates failed.** The encoding didn't just fail to move far-argmax — it
regressed it ~40% relative (0.339→0.209), with near-argmax also down (0.895→0.789) and ceiling-far
slightly down. The val-crop proxy (0.403, family-best) was again anti-correlated with held-out
quality — third confirmation of the EXP-BALL-46 lesson. Plausible mechanism for the regression:
collapsing appearance to ONE gray frame costs more far-band discrimination than the diff channels
return (far balls are slow in most GT frames → weak diff signature; compression flicker lives at
ball scale → noisy diffs; and the GT-guarded hard negatives were mined against gray3 models'
confusions). **Per the plan gate: the motion/color thesis is re-examined before any superstore /
chroma build — the 55 GB store is NOT justified on this evidence.** A softer variant (replace only
one history frame, keep two appearance frames) is a possible cheap follow-up but is NOT queued.
The diff3 machinery stays (default-off, byte-identical, tested) — the negative result is the value.
Data: `G:\ballresearch\<run>\cands_spc_df3.pkl`, `G:\ballresearch\encoding\{train_df3.log,
sweep_encoding.log}`; checkpoint `runs/hm_df3/best.pt` (ep17).

## EXP-BALL-50: the σ sweep is VOID — a CLI-σ precedence footgun trained hm_sig30 at σ=4; fixed (2026-07-15)

**Trigger:** pre-flight verification of the "in-flight σ sweep" (EXP-BALL-49's `sigma_exp` task) before
reading its results.

**Finding — the footgun:** `HeatmapCropDataset.__init__` did
`self.sigma = data.get("summary", {}).get("sigma", sigma)` — the store summary **always** won over the
constructor/CLI σ, so `train_v4_heatmap --sigma X` on a prebuilt store silently trained at the store's
build-time σ. Verified against the actual sweep launcher (`G:\ballresearch\selector\sigma_exp.ps1`): it
ran `training.train_v4_heatmap --out G:/ballresearch/<run>/crops_reolink --sigma 3.0` with **no
rebuild**, and `crops_reolink`'s summary records `"sigma": 4.0`.

**Verdict on the sweep:**
- **`hm_sig30` trained at σ=4.0, not 3.0 — it is an hn4-recipe replica** (val-crop recall ~0.39 matches
  the hn4 family) and says nothing about target sharpness. Do not read `cands_spc_sig30` as a σ=3 result.
- The sweep never completed anyway: `sigma_exp.status` stuck at "dump sig30" since 07-14 17:41, the σ=2.5
  arm never started, no `sigma_exp.done`.

**Second footgun in the same family (fixed together):** `_DynSigmaDataset`/`_DepthDataset` silently
substituted a mid-field default for a missing per-item `depth` (`r.get("depth", 0.5)` / `0.0`), so
`--dynamic-sigma` on a depth-less store would have trained EVERY positive at one constant σ≈3.25 without
erroring. The live risk is real: `crops_reolink_dyn` is **partially** depth-recorded (21,133 of 45,164
positives) — it looks depth-ready and isn't.

**Fix (this commit):** (1) σ precedence — `--sigma`/constructor σ default is now a `None` sentinel; an
explicit value WINS over the store summary, `None` defers to it (fresh builds default 4.0); (2)
`require_positive_depth()` hard-fails `--dynamic-sigma`/`--far-weight` when any positive lacks `depth`,
and the datasets read `r["depth"]` strictly. Unit tests cover both.

**Next:** re-run the sweep corrected (σ=3, σ=2.5 + dynamic-σ after completing `crops_reolink_dyn` depth
coverage) — scheduled after the current multi-game hn2/4/5 dump batch drains the GPU.

## EXP-BALL-49 [CORRECTED 2026-07-14]: dynamic-σ WAS wrongly dismissed — ball size DOES vary ~4→17px with depth; my "constant size" was a flawed measurement (2026-07-13/14)

**CORRECTION (2026-07-14, after Mark challenged the constant-size claim — he was right):** the
conclusion in the original entry below (dynamic-σ dead, ball size constant) is **WRONG**. Two errors:
1. **Wrong warp.** I explained `FieldWarp` (`training/data_prep/field_warp.py`, which normalizes ball
   size from a size-vs-row gradient) — but that is unused training code. The ACTUAL product warp is
   `CropIsoWarp` (`video_grouper/inference/iso_warp.py`): a plain field-band crop
   (`img[y_top:y_bot]`) + a single **isotropic** `cv2.resize` by `scale=target_width/src_w` (same
   factor both axes). It does NOT depth-normalize — its size normalization is CROSS-CAMERA angular
   scale only (Dahua vs Reolink panorama width). Perspective is preserved, so far balls ARE smaller.
2. **Flawed measurement.** My "constant ~6px" area-threshold blob measure captured the ball's
   ~constant bright specular CORE, not its true extent — it badly under-measured near balls (17px→5px).

Geometry (a projected 22 cm ball via the field homography — exact, not a pixel measure) shows the real
gradient:

| depth (far→near) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| Cleveland diam px | 3.8 | 6.0 | 8.5 | 11.2 | 14.2 | 17.5 |
| Spencerport diam px | 3.8 | 5.7 | 7.9 | 10.3 | 13.0 | 15.9 |

A **4–4.6× range**. So **dynamic-σ IS motivated**: fixed σ=4 (target blob ≈16px) fits NEAR balls
(~17px) but is ~4× too big for FAR balls (~4px) — exactly the weak band. A depth-scaled target σ
(tight far ~1.5, broad near ~5) matches the ball. The eval-integrity + reference-GPU findings below stand;
only the dynamic-σ conclusion is reversed. Next: analyze the in-flight σ=3 fixed sweep (a half-measure —
a sharper *constant* σ helps far but hurts near), then run dynamic-σ properly (depth-scaled, tuned).
Original (wrong) analysis kept below for the record.

---

**[SUPERSEDED — the reasoning below reached the wrong conclusion; see CORRECTION above]**

**Trigger:** Mark — "the heatmap blob should NOT be a constant size; the ball gets bigger/smaller with
depth" → try dynamic-σ (Experiment A: per-sample target σ scaling with field depth) as a separate
"flavor" vs a size head (Experiment B), and keep the GPU busy overnight.

**Method:** BEFORE spending GPU-hours, measure the premise directly on the champion store
(`crops_reolink`, the hn4 data). Key realization: the detector does NOT see the source panorama — it
sees `_native_iso_warp` dewarped BAND crops. Recompute each positive crop's faithful field depth exactly
as `build_heatmap_crops` records it (`depth = clip(warp.points([(bx,by)])[0][1] / bh, 0, 1)` — the
ball's warped band-y; a pure geometric transform, no decode), then measure the ball's apparent diameter
in the crop, binned by depth (n=4712 matched positive crops across Cleveland/Cuyahoga/Pittsford).

**Result — ball diameter is FLAT across field depth:**

| dby/bh depth band | n | mean diam | median |
|---|---|---|---|
| 0.00–0.20 (far) | 836 | 5.83 | 5.97 |
| 0.20–0.30 | 1331 | 5.97 | 6.18 |
| 0.30–0.40 | 402 | 6.30 | 6.68 |
| 0.40–0.55 | 297 | 5.66 | 6.08 |
| 0.55–0.90 (near) | 326 | 5.41 | 5.53 |

If anything the FAR balls are slightly BIGGER than near — the opposite of dynamic-σ's assumption.
Vision-confirmed on rendered crops (far→near): the ball is a ~6px blob everywhere; the high-depth
"near" crops mostly contain large white PLAYERS (~80px), not a bigger ball. Depth is also heavily
concentrated (median 0.255; ~95% in 0.1–0.4), so dynamic-σ (σ 2→8 over depth 0→1) would emit σ≈3.3 for
virtually every ball regardless.

**Conclusion:** Mark's intuition holds in the SOURCE panorama, but the `iso` in `_native_iso_warp` is
literal — the isometric field-plane warp NORMALIZES apparent ball size before the detector sees it. So a
FIXED σ is correct and **dynamic-σ is not just unhelpful, it is counterproductive** (it would paint
oversized targets on near balls that aren't actually bigger). Flavor A is DEAD. The `--dynamic-sigma`
code (e94de34) is kept default-off with a "dominated — see EXP-BALL-49" note (not reverted: preserves
the machinery + the documented negative result).

**Evidence-motivated replacement (running — `sigma_exp` task):** the ball is ~6px but fixed σ=4 paints a
~16px target blob — too broad. The real lever is target SHARPNESS, not depth-dependence → a fixed-σ
sweep (σ=3, σ=2.5 vs hn4's σ=4), from scratch, same recipe (`--base 24 --epochs 40`), dumped + swept on
held-out Spencerport. Chained after the Iron dump. [results pending]

**Also this session (verification, not new experiments):**
- **Eval-integrity re-verified (hn4/hn5 CLEAN):** direct scan of `crops_reolink` for held-out
  contamination → **0** crops from Spencerport 05.31 and **0** from Iron 06.15 (the 5207 "05.31" and
  5149 "irond" hits are same-date West-Seneca and trainable 06.04-Irondequoit — date/name collisions,
  not the held-out games). The EXP-BALL-48 results — the Spencerport head-to-head
  (ours 0.71 vs the reference model 0.44) and the standalone Irondequoit result (ours 0.71, no reference
  comparison) — are NOT detector-contaminated.
- **Latent leak FIXED in `train_v4_heatmap`:** its far_label `--rebuild` path guarded only Spencerport;
  `heat_0615_*` + `iron_ourloss_spans` (both = held-out Iron 06.15) would have leaked into a rebuild.
  Added `2026.06.15` + `0615` to `HELD_OUT_TOKENS`, removed the `heat_0615` training-polygon entry.
  hn4/hn5 used a separate crop-store path that excluded the held-out games (removed from the repository;
  private archive), so no
  existing model is affected — this only hardens the far_label trainer.
- **The reference aim batch is CPU/RAM-bound, NOT GPU-bound** (Mark's correction — verified), so a GPU
  training coexists with it — which is the parallelism the overnight plan uses.

## EXP-BALL-48: oob_w — oob0 tried then REVERTED (wrong metric); + we already BEAT the reference model on Spencerport 0.71 vs 0.44 (2026-07-13)

**Trigger:** the new multi-game viewport-vs-reference sweep (`sweep_viewport.py`, scores our planned
viewport vs the reference model's corrected aim across games/configs) flagged `oob0` (oob_w=0) as the best config
on BOTH Spencerport + Chili — higher reference-agreement AND fewer divergence windows.

**Method:** validated against HUMAN GT (not just reference-agreement) via `oob_eval.py` — rerank's SELECTED
pick vs `ball_labels` at R15m, far/near bands, oob_w in {0,1,2,4}, on both held-out games.

**Result (selected recall vs GT):**

| game | band | oob_w=2 (old champion) | oob_w=0 |
|---|---|---|---|
| Spencerport 05.31 | far / near | 0.384 / 0.385 | **0.412 / 0.431** |
| Irondequoit 06.15 | far / near | 0.301 / 0.433 | **0.318 / 0.523** |

Monotonic on Spencerport (oob_w 0 best → 4 worst) with fewer miss frames (7552 vs 9281). The off-field
pin (added EXP-BALL-38 for genuine ball-exits / restart spots) was pulling the track toward field
boundaries during NORMAL play → wrong picks + misses + off-frame viewport centers (the symptom that blew
up on the BU14/Chili out-of-distribution game: plan centers ran to x=-433/7960, off-frame).

**Adopted oob_w=0, then REVERTED — I'd measured the wrong stage.** The `oob_eval.py` above scored
the RAW rerank-selected pick. But the product is the PLANNED VIEWPORT (rerank -> bridge_aerial_gaps ->
kalman -> upsample -> plan_camera). Scoring that vs GT (`adjudicate.py`, R15m, on the SHIPPED pipeline)
FLIPS the result — oob_w=2 wins on BOTH held-out games:

| planned-viewport recall vs GT | oob_w=2 | oob_w=0 |
|---|---|---|
| Spencerport all / far | **0.707 / 0.682** | 0.654 / 0.615 |
| Irondequoit all / far | **0.714 / 0.562** | 0.689 / 0.523 |

So `oob_w` reverted to **2.0** (the EXP-BALL-38 default stands). The oob pin's boundary "misses" are
GOOD — the bridge/kalman coast through them onto the ball; oob0's fewer-but-wronger raw picks smooth into
worse viewport centers. **METHODOLOGY LESSON (load-bearing): evaluate configs on the PLANNED VIEWPORT vs
human GT (`adjudicate.py`), NOT raw-selected recall (`oob_eval.py`) and NOT reference-agreement
(`sweep_viewport.py`).** reference-agreement is an actively bad objective — it pulls toward the reference model's
mediocre recall.

**BUT the adjudication surfaced the headline win: we ALREADY BEAT the reference model on Spencerport** (the only held-out game with a reference aim).
Per-GT-frame, ball-in-view @ R15m (shipped oob_w=2), Spencerport head-to-head: OURS **0.71** vs the reference
model **0.44** (net +362 frames; far 0.68 vs 0.46). Irondequoit is a standalone result with no reference
comparison (the reference model produced no aim for 06-15): OURS **0.71**, far 0.56.
On Spencerport the selector (v7) + tracker is well ahead of the reference model's own ball target on the metric that matters.
CAVEAT: the human GT skews toward HARD/far frames (some divergence-mined on the reference model failures), so 0.71
vs 0.44 is the head-to-head ON THE EVAL SET, not the uniform whole-game rate — but it IS a fair
same-frames comparison, and we're clearly ahead where it's hard.
**Data:** `adjudicate.py`, `adj_iron.py` (planned viewport vs GT); `oob_eval.py` (raw-selected, the
misleading proxy); `sweep_viewport.py` (reference-agreement).

## EXP-BALL-47: "detector misses near-aerial ball at 3:08-3:10" = near-range PERSON distractors outrank the in-candidate ball (2026-07-13)

**Trigger:** Mark's review of `spc_hn4_clip` (hn4+v7, Spencerport 05.31): "misses near-range balls in the
air directly in front of the camera — e.g. ~3:08-3:10 the ball crosses L->R and the detector doesn't
fire at all."

**Method:** mapped clip 3:08-3:10 -> global frames 7152-7232 (fps 20, camera-path g_start 3392); rendered
the detector's DEWARPED+MASKED band input (what hn4 actually sees) with all 24 candidates overlaid
(red=#1, orange=rank 1-4, green=5+), frame-by-frame (`frames_308.py`/`probe_308.py`). No human GT in this
window -> adjudicated by vision.

**Finding — NOT a recall miss; a RANKING/precision miss.** On every inspected frame the ball WAS in the
candidate set (rank ~2-4). The detector's #1 score repeatedly went to NEAR-RANGE false positives directly
in front of the camera: the COACH standing at the near touchline (his head = a big, confident, ball-like
blob — g7192 #1 pick (3047,1399) sits on him at score 0.82) + near-grass/shadow peaks
((7248,1167),(5822,1424),(3047,1399)) + recurring STATIC right-sideline distractors ((6303,68x),
(5514,362)). The ball tracks as #1 during the center-left dribble (g7152-7168), then drops to orange once
it's played L->R and a near-person peak outscores it.

**Why it reads as "camera loses the ball":** the viewport is pulled toward the confident near peak
(coach), not the ball.

**CORRECTION (2026-07-13, later — grounded in `static_diag.py` over the full Spencerport game):** an
earlier draft here claimed `static_persistence` (`static_w=2.0`) REWARDS a stationary candidate. That is
BACKWARDS — the emission is `+ static_w * pers` (a COST the Viterbi minimizes), so persistent candidates
are PENALIZED (`pers` = fraction of frames a candidate's ~2m WORLD cell is occupied, computed over the
whole game). What the occupancy map actually shows:
- It DOES catch genuinely-fixed distractors: goals/corners/far-sideline cells hit occ **0.6-0.94** (e.g.
  the recurring `(6303,686)`, `(1612,467)` peaks) -> penalized ~1.9 nats. Mark's "don't reward static"
  is already implemented for these.
- It does NOT catch the 3:08 coach: `(3047,1399)` occ = **0.012 at 2m, 0.007 in image-space** — the
  detector only false-fires on him ~1% of frames, so he is a TRANSIENT false peak, not a persistent
  object; persistence can't apply. (Coarsening to 10m makes it worse: coach 0.11 vs GT-ball regional occ
  median 0.22 / mean 0.33 — the ball legitimately dwells in busy regions/goalmouths, occ up to 0.94, so
  a hard high-occupancy veto would kill the ball AT GOALS.)
- So the coach needs the DETECTOR to stop firing on him (mining) + the size prior — NOT persistence.
- Real persistence improvement (Mark's idea, refined): a LOCATION-AWARE penalty — penalise persistent
  candidates at the SIDELINE / technical-area (where the ball never dwells) hard, stay gentle at
  goalmouths (where the ball scores). Testable on cached dumps (no retrain).

**Levers (all aimed at this exact mode):**
1. **Hard-negative mining (hn4/hn5)** — near-range person/shadow peaks are confident IN-FIELD distractors
   = the mining target; hn5's 782 negs include them. Direct fix: lower their score -> ball
   returns to #1.
2. **`size_px` prior is DORMANT** — a near coach-head peak is far larger than the perspective-expected
   near-ball diameter; the size-vs-expected penalty (`sweep_tracker._prior_size`) exists but `size_px` is
   never populated (candidates carry `None`). Wiring `size_px` through `extract_peaks` (plan Phase 3)
   would cheaply kill oversized near peaks.
3. **Selector location-aware persistence** — `static_persistence` already penalises persistent FIXED
   distractors (goals/corners/sidelines, occ 0.6-0.94) but (a) the near-range coach isn't persistently
   detected so it can't help him, and (b) it can't be a hard veto because the ball visits busy goalmouths
   (occ up to 0.94). Refinement: weight the persistence penalty by how rarely the BALL dwells at that
   location (hard on sideline/technical-area, gentle at goalmouths). See CORRECTION above.

**Caveat:** can't rule out true recall misses on the fastest airborne frames without GT labels there; but
on all inspected frames the ball was in candidates. **Data:** `frames_308.py`, `probe_308.py`,
`band_g7192.png` (sent to Mark). Cross-ref EXP-BALL-45 (distractor bucket), EXP-BALL-46 (hn4/hn5 mining).
**Next:** re-check this window with hn5 candidates on CHAIN DONE; wire `size_px` and re-eval selection.

### Size-lever prototype — the arc (2026-07-13, Mark-driven)

Prototyped the size idea on the cached flag (0:33 AR) + coach (3:08) windows. Four corrections, each
from Mark, each verified with numbers — the PRINCIPLE is right, the MEASUREMENT is the bottleneck:

1. **`size_px` from the detector heatmap is useless** (my first attempt). The heatmap is a trained
   fixed-σ gaussian, so its blob is ~constant ~13px for *everything* it fires on; `blob/expected` just
   penalised FAR candidates (tiny expected) and ignored the near distractors. Wrong signal.
2. **Measure the ACTUAL object blob in the dewarped image, not the heatmap** (Mark). Corrected
   `object_size()` (foreground-vs-grass connected component). Then the AR reads 60-82px and the coach a
   clean **210-225px** vs a ball's ~13-16px — size IS informative.
3. **The `size/expected_GROUND` ratio is aerial-unsafe** (Mark): a near AIRBORNE ball projects high in
   frame → ground homography says "far" → tiny expected → big ratio → a real aerial ball would be
   rejected (the exact far balls we want to win). So the gate must be **absolute size + shape**, not
   relative-to-position.
4. **Wire size CONTINUITY** (Mark): a ball's apparent size can only change as fast as perspective
   allows, so penalise size JUMPS — catches a small-ball→big-person handoff while ALLOWING an aerial
   ball's smooth growth (aerial-safe by construction). Added `RerankConfig.size_cont_w` (default 0;
   transition penalty on the deviation of the frame-to-frame size ratio from the expected-diameter
   ratio; smoothed per-candidate sizes to fight measurement noise).

**Results (replay on cached windows, v7 selector + champion config):**
- **Coach (in-field, clean measurement):** `size_cont_w=8` correctly REJECTS the jump to a 224px person
  (selected→None, 11/32 frames changed) while leaving size-continuous tracks alone. **Mechanism
  validated.**
- **Flag (AR at the field-edge corner):** ~no effect (1/39). Two reasons: (a) the AR reacquires through
  the MISS state and `size_cont_w` only covers direct candidate→candidate transitions (not
  miss→reacquisition); (b) the AR's object size is UNreliable at the mask edge (reads 59→14→86 even
  smoothed — at some frames it measures ball-sized).

**Conclusion:** the size-continuity mechanism works where the size is measurable; the blocker is a
**reliable image size-measurement at field edges** (foreground thresholding fails there). Real fix =
a person/object detector for size (plan Phase 4 person head), which is also the aerial-safe
"is-this-a-person" signal. Plus `size_cont_w` needs extending through miss→reacquisition (carry pre-miss
size in the miss state) and a held-out aerial-recall check before adoption. `size_cont_w` committed
default-OFF (dormant until `Candidate.size_px` is populated). The size-free alternative for the flag
remains the ANCHOR approach. **Data:** `redetect_size.py`, `replay_size.py`, `replay_coach.py`,
`resize_windows.pkl`/`resize_coach.pkl`.

## EXP-BALL-46: detector hard-neg retrain — hn4 (GT-guard) BEATS hn2 on held-out; the poison-bug arc + a second negative set; hn5 in progress (2026-07-13)

**The poison bug (caught by Mark).** The original hard-negative miner (removed from the repository; details
in the private archive) mis-handled exactly the hard frames the far-label
sets cover: on those frames it cropped the REAL BALL as a "negative." Mark caught
real game balls in the mined set. Poison: a from-scratch train
on that store teaches the detector to SUPPRESS the ball.

**Two guards added (both verified before any training).**
- `--use-gt` (GT-guard): mine only on HUMAN-GT frames, using the true ball as the exclusion centre.
  Verified min 83px from GT, 0 violations, 480 clean crops; vision-gated.
- A second, scalable negative set without human GT, built with the help of a reference model's outputs
  (method in the private archive; tooling removed from
  the repository), over the 15 training games. Held-out Spencerport/Irondequoit excluded.

**hn4 = from-scratch on `crops_reolink` (old `hardmine` negs REMOVED) + 480 GT-guarded
negs.** (Fine-tune rejected — hn3/hn3b regressed, EXP-BALL-27: hard negs belong in a FULL retrain, not
a warm-start.) 40 epochs, early-stopped ep9, best=ep5. Val-CROP recall 0.386(ep5)→0.368(ep9),
fp_on_bg 333→127 — this LOOKED like over-suppression.

**But held-out says hn4 BEATS hn2.** Candidate ceiling + score-argmax on the held-out Spencerport 05.31
clip (frames 3392–9388, 134 GT: 115 far / 19 near), R15m, via `ceiling_hn4hn2.py`:

| metric (R15m) | hn4 (best=ep5) | hn2 |
|---|---|---|
| CEILING all | **0.970** | 0.955 |
| CEILING far | **0.965** | 0.948 |
| CEILING near | 1.000 | 1.000 |
| ARGMAX all | **0.418** | 0.351 |
| ARGMAX far | **0.339** | 0.296 |
| ARGMAX near | **0.895** | 0.684 |
| RANK far absent | 0.03 | 0.05 |

Hard-neg training did exactly what it should: distractors score lower → the true ball is the top peak
more often (argmax up in EVERY band) AND the ceiling ROSE (ball still in candidates). **Lesson:
val-CROP recall ≠ held-out detector quality — judge detectors on held-out ceiling/argmax, not the
crop-val recall curve.** (An overnight "hn4 is a wash" read from the recall curve was WRONG.) Caveat:
1 clip / 1 game / mostly-far — needs the full both-games eval (Irondequoit too) to confirm.

**Viewport check:** plan-scored hn4+v7 = 0.716 human-tier ball-in-fixed-viewport, 3 loss-windows; clip
rendered + sent to Mark. (Render/plan consume the selector `.pt`, NOT the `.npz` — the `.npz` is a numpy
archive and `torch.load` chokes on it: `file in archive is not in a subdirectory: schema.npy`.)

**hn5 (in progress).** The second negative set over 15 games yielded 782 crops (~52/game) — MODEST; the
intended value is venue diversity (15 games), not raw count. hn5 =
clean positives + 782 of these negs, from-scratch, 20 epochs (best.pt on val-recall improvement).
Training done 14:46, best.pt=epoch 13 (val-crop recall 0.389, marginally above hn4's 0.386).

**hn5 RESULT — REGRESSION, DO NOT ADOPT.** 3-way held-out ceiling/argmax on the Spencerport clip
(3392-9388, R15m):

| metric | hn5 | hn4 | hn2 |
|---|---|---|---|
| CEILING far | 0.939 | **0.965** | 0.948 |
| ARGMAX all | 0.254 | **0.418** | 0.351 |
| ARGMAX far | 0.148 | **0.339** | 0.296 |
| RANK far absent | 0.06 | 0.03 | 0.05 |

hn5 is the WORST of the three — ceiling BELOW baseline hn2, and argmax-far (0.148) roughly HALF of hn2's
(0.296). The 782 hn5 negatives OVER-SUPPRESSED, especially far balls — the opposite of the
GT-guarded hn4. Note hn5's val-crop recall (0.389) was the HIGHEST of the family yet it's the worst
held-out detector — a second, stronger confirmation that val-crop recall does NOT predict held-out
(cf. hn4, where the reverse held). Likely cause: the hn5 negatives sit near ball-like far detections and
teach the net to suppress them.
**Verdict:** hn4 (GT-guarded) remains the best detector; the hn5 negative set failed.
Adopt hn4 over hn2 pending an Iron-clip confirmation; drop hn5.

**Takeaway:** the SELECTOR (v7, EXP-BALL-44) is still the biggest win, but the detector B-track is NOT
dead — GT-guarded hard-neg mining gives a real (small) held-out gain (hn4 > hn2). hn5 tests whether
scaling clean, venue-diverse negatives helps further. **Data:** `ceiling_hn4hn2.py`,
the hard-negative miner (`--use-gt`; removed from the repository). Cross-ref EXP-BALL-27
(fine-tune regression), EXP-BALL-44 (v7 selector), EXP-BALL-45 (3-cause detector diagnosis).

## EXP-BALL-45: cross-game detector difficulty — the hard games are 3 DISTINCT causes, not "lighting" (2026-07-12)

**Method:** `crossgame_diag.py` — per game with a candidate dump, our-detector-finds-reference-ball rate
(any of our top-24 within 100px of the reference model's top detection = our ceiling proxy) + the reference model median
confidence (the reference model emits a detection on ~100% of frames, so COVERAGE is uninformative — only its
CONFIDENCE discriminates). Then VISION-inspected a sample frame from the 4 hardest.

**Ranking (our_finds_ref / ref_conf):** worst Lakefront-Sullivan 06.06 (0.633/0.464), Cleveland 05.09
(0.688/0.381), Pittsford 06.01 (0.703/0.439), West Seneca 05.31 (0.706/0.501), Cuyahoga 03.21
(0.722/**0.298** — lowest conf of any game), Fairport 05.30 (0.753/0.385); easiest Pittsford 05.07
(0.902/0.714). Held-out Iron 06.15 is ABSENT (it is not in the detections archive this ranking reads) but is the true
worst by GT (ceiling 0.35).

**Visual diagnosis — low confidence is THREE distinct causes, and only ONE is lighting:**
1. **Background distractors / far play (biggest bucket, most games):** Lakefront-Sullivan + Fairport
   05.30 are multi-field TOURNAMENT complexes shot with play at the FAR touchline — the frame contains
   OTHER games' soccer balls, parked cars, tents, crowds right where the tiny far ball is; Cleveland
   adds a painted midfield logo + mottled turf. → hard-negative mining (adjacent balls, cars, logos,
   line intersections), the classic B-track.
2. **Out-of-distribution surface:** Cuyahoga 03.21 = indoor dome, deep-blue turf, flat artificial
   light, extreme fisheye → grass-trained detector is off-domain (drives the reference model's 0.298 too). Indoor
   is IN SCOPE (DECISIONS 2026-07-12) → needs turf/dome labels in DETECTOR training.
3. **Backlight:** Iron 06.15 golden-hour (the only pure lighting case) → lighting robustness /
   pre-detection tone normalization.

**Takeaway:** CORRECTS the earlier "find the rough-lighting games" framing — lighting is 1 of 3, and
the dominant, most-fixable cause is DISTRACTOR-heavy tournament venues (hard-neg mining), not sun. All
three are DETECTOR-track (raise the candidate ceiling), orthogonal to the SELECTOR track (v7/mid gold),
and confirmed by Mark against his venue memory. **Data:** `crossgame_diag.py`; frames inspected
2026-07-12. **NEXT (detector roadmap, ranked by leverage):** (a) hard-neg mining on adjacent-field
balls + clutter; (b) indoor/turf labels + training; (c) backlight tone-normalization / golden-hour data.

## EXP-BALL-44: v7 selector retrain (+226 mid, +63 near gold) — beats v5 on EVERY band, PROMOTE (2026-07-12)

**Trigger:** EXP-BALL-43 showed v6 lifted near/mid but traded ~5pts Spencerport far, and mid was the
weakest + only un-labeled band. Mark labeled 5 mid venues (240 frames) + more near. v7 retrains with
two label sources: labels from a reference model, supplemented by the consolidated human annotations
(+226 mid / +63 near; held-out excluded; far human labels at default weight).

**Result — per-band GT-in-view (`band_diag.py`, tool since removed; R=100px viewport containment), v5 / v6 / v7:**

SPENCERPORT 05.31 (n=1351: near 47 / mid 108 / far 1196)
| band | v5 | v6 | v7 |
|---|---|---|---|
| near | 0.702 | 0.787 | 0.723 |
| mid  | 0.731 | 0.852 | **0.870** |
| far  | 0.844 | 0.795 | **0.868** |
| ALL  | 0.830 | 0.799 | **0.863** |

IRONDEQUOIT 06.15 (n=576: near 166 / mid 99 / far 311; DETECTOR-limited, ceiling ~0.35, golden-hour)
| band | v5 | v6 | v7 |
|---|---|---|---|
| near | 0.578 | 0.681 | 0.627 |
| mid  | 0.747 | 0.869 | **0.869** |
| far  | 0.701 | 0.772 | **0.823** |
| ALL  | 0.674 | 0.762 | **0.774** |

**v7 beats v5 (current champion) on EVERY band on BOTH games** — near +.02/+.05, mid +.14/+.12,
far +.02/+.12, ALL +.033/+.100. The mid gold did what the band analysis predicted: MID 0.73->0.87
(Spc) / 0.75->0.87 (Iron). And v7 RECOVERED v6's far trade (Spencerport far 0.795 v6 -> 0.868 v7,
now ABOVE v5's 0.844). vs v6: v7 keeps mid, fixes far, best ALL; the only give-back is NEAR (v7
0.723/0.627 < v6 0.787/0.681, but still > v5) — v6 over-fit near, v7 balances. Irondequoit ALL rose
0.674->0.774 (+.10) despite an unchanged detector ceiling (same dump) — the selector coasts/selects
better through the golden-hour gaps but cannot exceed the 0.35 ceiling (DETECTOR-domain, GAMES.md).

**DECISION: PROMOTE v7** (strictly dominates v5 across all bands/games; mid gold transfers cleanly).
**NEXT:** (a) deploy v7 into the ball_select step (copy to models/, register, re-run EXP-BALL-42
aim-matching on v7); (b) human render-watch on a held-out clip through v7; (c) optional v8 to recover
near vs v6 by up-weighting near gold; (d) Irondequoit-type venues need the DETECTOR/lighting track,
not more selection gold. **Data:** `band_diag.py` (since removed), `selector_v7.npz` (parity 3.87e-07).

## EXP-BALL-43: v6 selector retrain — band-decomposed; near/mid WIN, far trade masked by far-heavy GT (2026-07-12)

**Context (+ a process failure to record):** `selector_v6` (the selector trainer on two label sources: labels from a
reference model, supplemented by the 15-game human adjudication labels, incl. EXP-BALL-41's ~500 near/close-ball labels; built 07-10 22:50 from
`ball_labels` consolidated 07-10 22:37, so it DID ingest the recent labels) was trained but never
written up. As a result an overnight aim-matching pass (EXP-BALL-42) ran on v5, and v6 was first
mis-read as a REGRESSION from the Spencerport aggregate alone (0.830→0.799). Decomposing by depth band
on BOTH held-out games flips that read. Lesson: a trained model with no EXPERIMENTS entry is invisible
and will be re-litigated — write up every retrain.

**Method:** `band_diag.py` (tool since removed) — champion tracker/planner, GT-in-viewport per depth band
(far d01<0.34 / mid 0.34–0.67 / near >0.67) + detector ceiling (nearest candidate ≤100px) +
selected-on-ball, selector v5 vs v6, on held-out Spencerport 05.31 and Irondequoit 06.15.

**Result — GT-in-viewport (v5 → v6):**

| band | Spencerport (n) | Irondequoit (n) |
|---|---|---|
| near | 0.702→0.787 (47) | 0.578→0.681 (166) |
| mid  | 0.731→0.852 (108) | 0.747→0.869 (99) |
| far  | 0.844→0.795 (1196) | 0.701→0.772 (311) |
| ALL  | 0.830→0.799 | 0.674→0.762 |

v6 improves NEAR and MID on BOTH games (mid +.12 each) and is a net win on Irondequoit (+.088). The
Spencerport aggregate dips ONLY because its GT is 88% far (1196/1351) and v6 traded ~5 pts of far —
the band where v5 was already strongest — for the near/mid gains. v6 is a near/mid WIN with a far
trade, not a regression.

**Detector ceiling = the other, venue-dependent wall:** Spencerport ceiling@100 ~0.68–0.77 (ball
usually IS a candidate → SELECTION-limited); Irondequoit ceiling@100 near 0.277 / mid 0.424 / far
0.379 (ball rarely a candidate → DETECTOR-limited). Selection labels lift selection-limited venues;
detector-limited venues need detector work (hard-neg / ROI detection), not selection gold.

**Conclusion / NEXT:** (1) v6's near/mid gains are real and label-driven → promote v6 or retrain v7,
but WEIGHT THE FAR GOLD so Spencerport far doesn't regress. (2) **MID is the highest-value next label
set** — weakest band (v5 0.73–0.75), the ONLY band with no dedicated GT, already +.12 from adjacent
near labels; Mark to label mid-range. (3) The bottleneck is per-venue: Spencerport=selection,
Irondequoit=detector. (4) EXP-BALL-42's aim-matching numbers were on v5; re-run on the promoted
selector once chosen. **Data:** `band_diag.py`, `v5v6.py` (server; both since removed); `selector_v6.npz`.

## EXP-BALL-42: homegrown viewport vs the reference-model ball-target — aim-matching validation (2026-07-11)

**Trigger (Mark):** stop leaning on sparse human GT — the real question is whether OUR viewport
looks the same DIRECTION as the reference model's per-frame ball target (captures the action). Validate against
the reference model's dense coordinates; human GT overrides where it exists.

**The reference (fresh aim, not the broken legacy file):** the per-game legacy app viewport sidecar
is corrupt (near-constant center, corr 0.28 vs GT). Instead used a FRESH per-frame reference
ball-target track for held-out Spencerport 05.31 (details in the private archive): 80,464 per-frame
`{xy}` targets in source px (7680×2160). Validation: **aim↔GT corr 0.773** (offset 5) — the fresh
target genuinely tracks the ball, unlike the legacy viewport file. **Preserved to F: next to the
video** (reference aim sidecar + provenance README). Idempotent.

**Harness (`may31_compare.py`):** scores against a mixed-source scoring reference — human GT on frames
that have it, the reference-model ball target on all other frames.
Metrics — RENDERING containment (reference ball inside our planned viewport rect); GT-only
ball-in-view (human override subset); RAW selection coverage + localization (FOV-independent
tracking quality: how often we select a REAL ball, not coasted, and how close it sits to the ball).

**Baseline (champion config, current code `a6def50`, full 80k-frame aim):**
RENDERING containment **0.689**, GT-in-view **0.830**, RAW selection coverage **0.421**
(up from old-code 05-27's ~0.32), localization **median 319px** (48% <300px, 62% <500px). So when
we select, the track sits on the ball; ~58% of stride-4 frames have no confident ball and coast.

**Sweep 1 — viewport FOV (raises containment but it's a framing knob, not a tracking gain):**
widening zoom + missing/deadball HFOV lifts BOTH containment and GT-in-view monotonically with NO
regression — `zoom 52/50/66` → 0.706/0.844; `zoom 56/52/72 + missing80/deadball70` → **0.729/0.854**.
RAW coverage + localization are unchanged (FOV doesn't touch selection), so the gain is just zooming
out to cover the same tracking error. `select_max_gap_frames` (coast length) has ZERO effect on
containment.

**Sweep 2 — miss_scale (coverage cannot be cheated; champion is the optimum):**
scaling the learned per-frame miss cost — 0.6 → cov 0.311, loc 265px, but containment/GT DROP to
0.655/0.780 (coasts too much); 1.5/2.5/4.0 → cov climbs 0.54/0.74/0.89 but localization DEGRADES
319→379→517→571px and containment/GT FALL (the forced "selections" are distractors dragging the
viewport off the ball). **miss_scale=1.0 (champion) is the sweet spot** — the selector's learned
`p_none` is well-calibrated; the honest 42% coverage is right, and coasting beats guessing.

**Divergence — WHO IS RIGHT when we and the reference model disagree (Mark's key question):** on the 1351
May-31 frames that have BOTH human GT and an aim value — aim&GT-both-in-viewport 785 (58%);
**aim-OUT but GT-IN 336 (25%) — we diverge from the reference model's aim yet sit on the TRUE ball**;
aim-in/GT-out 51 (4%); both-missed 179 (13%). So of the 515 frames where our viewport does NOT
contain the reference model's aim, on **336 (65%) we are on the real ball** — the divergence is the reference model being
off, not us. And the **aim itself agrees with GT only 0.693** of the time, while OUR viewport
contains the true ball 0.830 — i.e. we are closer to truth than the reference model's own target is. The 0.689
aim-containment therefore UNDERSTATES quality: chasing aim past ~0.69 would pull us OFF the real ball.
(Caveat: this GT subset was mined at hard/reference-failure points, so it over-samples divergent frames;
on easy frames we and the aim agree — that is the 58% aim&GT-both-in bucket.)

**Conclusion:** on the dense reference-aim reference the homegrown viewport already "looks the right
direction" ~69% of all frames / 83% of human-GT frames. But the divergence breakdown shows the aim
is NOT ground truth (0.69 GT-agreement on hard frames), and where we diverge from it we are on the
real ball 65% of the time — so the target is human GT, not aim-parity, and we already exceed the
aim's own truth-agreement. The current selector/rerank config is validated as the tracking-accuracy
optimum (both directions of the miss-cost lever are worse). The only clean containment lever is FOV
width, a product/framing choice with a zoom-out cost — NOT a tracking improvement. Real headroom is
in selection coverage (the 58% coast) and the both-missed 13%, which need better detections/selector
(EXP-BALL-42-retrain), not planner tuning.

**Second game — 05-27 Chili Vortex (held-out, FULL game 16/16 dump chunks, active-play frames
11196-113968, n=102773; GT n=637):** the 05-27 reference ball-target track (118,227 `{xy}`) was
preserved to F: and its frame alignment to our frames was validated (corr **0.880**). Current-code champion (v5, full game):
RENDERING containment **0.711**, RAW coverage **0.665**, localization 325px, GT-in-view **0.694**;
DIVERGENCE aim&GT-in 408, aim-OUT&GT-IN 34 (we right), aim-in&GT-out 67, both-out 128; **aim agrees
GT 0.843**. The 10/16-chunk partial (0.707 / 0.685 / 0.701, divergence 30 vs 39) predicted the full
game within ~1 pt — the early easy-window number (0.80/0.85) did NOT; always run to full or a
representative fraction.

**HONEST two-game read (do not overclaim "we beat the reference model"):** vs our OWN old-code 05-27 baseline
(rendering 0.598 / coverage 0.32) the new code is a big jump on both games (coverage ~2x). vs THE REFERENCE MODEL
it is SPLIT: on May-31 our viewport is closer to the true ball than the reference model's aim (GT-in 0.830 vs aim's
0.693 GT-agreement; divergence 336 vs 51 in our favor); on 05-27 the reference model's aim is CLOSER to the true
ball than us (0.843 vs our 0.694; divergence 34 vs 67 against us). We win where the reference model struggles
(far/hard frames, May-31) and trail where its detector is solid (05-27; both-out 128/637 ~20%, and its
aim is genuinely good at 0.84). The gap is detector COVERAGE on hard far balls, not planner/selection
tuning — consistent with EXP-BALL-43's finding that 05-27-type venues are detector-limited (low ceiling).

**Data:** F: reference aim sidecars (05.31, 05.27); harness
`G:\ballresearch\selector\may31_compare.py` (env: GAME_DIR/AIM_PATH/DUMP_DIR/OFF_RANGE, CFG=json).
**NEXT:** retrain selector/detector to attack the both-missed + coast (the real headroom, not planner
tuning).

## EXP-BALL-41: position-based CLOSE-ball GT — 500 human labels across 14 venues (2026-07-10)

**Trigger (Mark):** the aerial ball-loss at Spencerport 0:48 is a NEAR-detection failure — the
detector drops big close balls (out of its far-trained scale). Fix = more near GT, "based on
POSITION relative to the field outline, not size."

**Queue (label-queue builder `--criteria near`; builder removed from the repository):** the geometric
ball-size estimate is useless for finding close balls (an airborne ball reads 7.6px; the metric maxes ~23px
game-wide and doesn't track visual size — the dump stores no actual blob size). Close-ball frames were instead
queued (the selection used ball positions from a reference model), and Mark labelled them.
Consecutive-frame spans were tried but read as duplicates (worsened by an out-of-order manifest bug, now
fixed: frames always emitted in ascending frame_idx). A separate `--criteria kick` mode for pure-aerial arcs
was wired but needs the full selector track.

**Result:** Mark labeled **500 close balls + 15 not_visible + 6 obscured + 2 out_of_play across 14
training venues** (12 sets 100%), ~207 of them `near_misrank` (the detector demoted the ball below a
distractor — the exact failure). "I love those, they are so easy." Held-out Spencerport/Iron-06.15
excluded (validation). NEXT (EXP-BALL-42): retrain selector/detector with this gold and measure the
held-out NEAR-band metric — does it move? Baseline near SELECTED is the open problem (EXP-BALL-19/20/29).

## EXP-BALL-40: aerial look-ahead interpolation bridge — NEGATIVE (no trustworthy landing) (2026-07-10)

**Case (Spencerport ~0:48, verified on the YouTube source + decoded frames):** a keeper
punts the ball high and long (airborne 0:48 -> >0:51, players looking up, ball leaves the
top of frame). The detector can't see the airborne ball; its ground candidates are the ball's
SHADOW (0.77), players, coaches, and a real spare ball on the ADJACENT field (0.845). The ball
IS in the candidate set only when on the ground; while airborne the track goes to MISS, then
re-acquires a coach's cap on the left (0.84). Root cause = both a detection hole (no airborne
ball) AND a world-model break (an aerial ball projected to the ground plane teleports).

**Fix attempted (Mark's idea):** OFFLINE look-ahead — bridge the flight by interpolating the
viewport from the launch point to the next STABLE in-field re-acquisition found downstream
(`bridge_aerial_gaps`, config `aerial_*`). Swept gate (consecutive-miss count, exit-speed) x
mode (hold/interp) x stability-K on both held-out games.

**Result — NEGATIVE, default OFF:**
- Ungated (any >=6-frame gap): fires on 500+ fragmented misses -> Spencerport SET-A 76->116,
  ball-in-view .830->.791. Helps Irondequoit (.616->.66) only because it replaces the Kalman
  coast on many gaps, not because it finds real landings.
- Gated to real launches (exit>=1.0 m/f, >=4 misses): does NOT fire on the 0:48 punt at all
  (short, slow-exit gap indistinguishable from an occlusion) yet still nets Spencerport SET-A
  76->84; metric fragile to the look-ahead cap (200 vs 240 frames swings SET-A 84<->72).
- The interpolation TARGET is the problem: for a long punt the only "stable" post-gap track is
  a distractor (coach's cap), and the pre-launch DRIBBLE velocity points opposite the punt.
  There is nothing trustworthy to interpolate to.

**Takeaway (Mark 2026-07-10, "we lose the ball once it leaves the ground"):** the real fix is
to STOP losing it — DETECT the ball in flight, or its ground SHADOW (which stays on the field
plane, so the homography/world-model works on it directly, and Mark spotted it in-frame). That
is a detection-level change, not a tracker post-process. `bridge_aerial_gaps` kept behind the
default-off `aerial_bridge_lookahead` flag for when a trustworthy landing signal exists
(player-convergence / shadow track).

## EXP-BALL-39: re-acquisition distance bias — hold near the loss point; SET-A far-swings-we-lose 52->36 (2026-07-10)

**Trigger (Mark):** the goal is the VIEWPORT in basically the right direction, not perfect detection
— a near distractor is fine (ball comes back to where the camera points); a FAR swing to the wrong
area (far-side crowd) is the real failure. 3-way partition (ours/reference/GT): SET A = far swing where
we disagree with the reference model (93 frames, 52 of them reference-is-right = we lose); SET B = we agree with
the reference model but ball elsewhere (85, both wrong).

**Lever:** a ball lost IN-FIELD (not OOB, not aerial) reappears NEAR where it was lost, so re-acquiring
FAR from the miss state is almost always a distant distractor. Penalise re-acquisition distance beyond
`reacq_free_m` so the track HOLDS near the loss point (viewport stays in the right area) and the ball
comes back to it. New `reacq_dist_w` / `reacq_free_m`, applied only to non-OOB/non-aerial miss->cand
transitions.

**Sweep + cross-validation (full-game, scored vs human GT + the reference model):**

| | ball-in-view | right-dir | SET_A | SET_A reference-right (we lose) |
|---|---|---|---|---|
| Spencerport baseline | .799 | .919 | 93 | **52** |
| Spencerport reacq 0.07/free6 | **.830** | **.932** | **76** | **36** |
| Irondequoit baseline | .614 | .827 | (no reference data) | - |
| Irondequoit reacq 0.07/free6 | .616 | .824 | - | - |

**Result:** Spencerport ball-in-view +.031, right-dir +.013, far-swings-we-lose **-31% (52->36)**;
Irondequoit neutral (no regression). **Adopted as the default** (reacq_dist_w=0.07, reacq_free_m=6).
The champion config in plan_camera_path / ball_select inherits it. NOTE: this shifts the champion
baseline for future comparisons.

## EXP-BALL-38: blanket boundary margin HURTS (catches distractors); needs a state gate (2026-07-10)

**Trigger (Mark, reviewing clip 1):** the end-line/dome detection margin (EXP-nearby, boundary
+250 px) made the render WORSE — it catches off-field distractors (the crowd/sideline).

**A/B on the clip-1 window (g 3392-9392), same selector/config, scored ball-in-viewport vs HUMAN GT:**

| detection mask | ball-in-viewport (vs GT) | selected detections OFF-field |
|---|---|---|
| **field-only (no margin)** | **119/130 = .915** | 86/326 (26%) |
| boundary +250 margin | 78/130 = **.600** | 98/366 (27%) |

**Conclusion — Mark is right, decisively.** The blanket margin drops ball-in-viewport 31 points
(.915 -> .600): it exposes the far-side spectator row + sideline crowd, which win selection on the
MANY in-field frames far more often than the margin saves a behind-goal ball on the FEW OOB frames.
My earlier "confirmed" (EXP end-to-end on loss #1's window ALONE) was too narrow — a single OOB
window looked good; the whole clip regressed. **Blanket margin reverted; clip planning is field-only.**

**The right fix (Mark's design) — a STATE-GATED off-field search (the OOB ball-state, plan 3b):**
default IN_FIELD -> only in-field candidates eligible for selection (off-field ignored). When the
track exits the field near a boundary and finds no in-field ball -> OUT state -> off-field candidates
near the exit become eligible (catch the ball behind the goal / over the line). When an in-field
candidate is re-selected -> back to IN_FIELD (off-field ineligible again). Detection keeps the margin
(candidates must EXIST off-field); SELECTION gates them by state.

**BUILT + RESOLVED (2026-07-10, same day) — the margin degrades DETECTION, not selection; NO gate
fixes it.** A/B on the clip-1 window vs human GT:

| variant | ball-in-viewport | off-field selections |
|---|---|---|
| **field-only** | **.915** | 26% |
| margin +250, no gate | .600 | 27% |
| margin + emission gate (p3/5/8) | .638 | 21% |
| margin + edge-directional TRANSITION gate (p3/5/8) | .631 | 27% |

Both gate variants failed. The transition gate (free continuation / OOB-reentry near the single
pinned exit edge; penalise only fresh miss->offfield grabs) left off-field selection UNCHANGED at
27% — because the harmful crowd sits ~7 px behind the far touchline, reachable as an in-field->
off-field "crossing" indistinguishable from a real far-line ball. **Candidate recall settles it:
ball-in-candidates R5m field-only .731 vs margin .679** (R10m .940 vs .903). Expanding the band
REGRESSES detection — the detector was trained at far_margin=400 band height, so a taller band
shifts its heatmap AND off-field junk fills the top-24, evicting real-ball candidates BEFORE
selection runs. **DECISION: ship FIELD-ONLY (.915). `offfield_gate` stays in code (default off,
tested) but is NOT the behind-goal fix.** The real fix would be a SECOND, targeted detection pass
beyond the exit edge at the TRAINED scale, triggered by the OOB state — not band expansion. Parked:
behind-goal is a small fraction of losses, field-only is strong; revisit after more GT / if priority.

## EXP-BALL-37: Dahua VIEWPORT-to-viewport — the app's viewport is good, OURS drifts (the real gap is ours) (2026-07-10)

**Trigger (Mark, the more important question):** forget the contaminated detector GT — does our
FINAL viewport match the app's viewport on Dahua? Both are per-frame source-pixel camera centers,
verified 1:1 aligned (EXP-BALL-36); compare directly over active play. No ball GT needed.

**Result — NO, and the gap is ours.** Chili-Dahua, active play, n=77,513 overlapping frames:
our-native-vs-app-viewport center distance **median 41 m (765 px)**, only 8.3% within 15 m
(norm-7680 slightly worse: 49 m). Vision-adjudicated (both viewports drawn as boxes): the app's
viewport is on the play in every sampled frame; OURS matches on ~1/3 (e.g. g=108074 both dead-on)
but on the rest DRIFTS onto the far-side crowd / tents (g=65093, 76720 — our box aimed at empty
grass/spectators while the play is elsewhere).

**Reconciliation of the Dahua picture (all three findings together):**
1. The reference model's raw per-frame DETECTOR is noisy on Dahua (confident grass FPs, EXP-BALL-36) — BUT
2. The app's final VIEWPORT is GOOD (it stays on
   the play) — so the app viewport is a VALID product-level reference even though its raw
   detections are not a valid GT.
3. OUR viewport is genuinely WORSE on Dahua: our detector candidates land on the far-side crowd/
   tents (the bright distractors), the tracker follows them, the viewport drifts. **This is a real
   product gap on Dahua, not a benchmark artifact.**

**Conclusion / action.** The Dahua deficit is ours and it's real at the viewport level. Fix path =
improve the Dahua detector/tracker, which needs trustworthy Dahua ball GT. **Queued
`chili_dahua_spans` far-label set** (200 active-play frames, 10 windows across both halves,
stride-8, hints from our dump not the reference model; served at the far-label landing) — the first real Dahua
ball GT. Angular-norm stays parked (EXP-BALL-36). Dahua remains Reolink-minority
([[reolink_primary_dahua_artifacts]]); this quantifies the gap so the label investment is a
deliberate choice.

---

## EXP-BALL-36: Dahua investigation — angular-norm is a wash + the Dahua benchmark is MISALIGNED (2026-07-10)

**Trigger (Mark):** Dahua campath scores are poor (Chili planned-view .297, Spencerport-Dahua .416
vs Reolink ~.82). Two hypotheses on the table: (a) far-side balls are sub-training-scale on the
4096-wide Dahua pano, fixable by isotropic up-scaling ("angular normalization"); (b) it's venue
diversity, not scale (the reference-label finding). Experiments on Chili-Dahua, off cached dumps + a
16-frame sample.

**Result 1 — angular norm ≈ wash at the CANDIDATE level.** Decomposing the campath score into
detector-recall vs selection, on the tier-B GT frames: native 4096 candidate recall R5m **.179**
(R2m .072, GT-candidate median score-rank 11); norm-7680 R5m **.170** (R2m .081, median rank **7**).
Upscaling helps rank + tight-recall marginally but does NOT raise R5m — the ball is absent from the
candidate set either way ~82% of the time. Campath planned-view .297 -> .203 with norm (small
sample). **Angular normalization is not the Dahua fix** (supports hypothesis b).

**Result 2 [CORRECTED 2026-07-10 same day — my first read was wrong].** I initially reported the
Dahua benchmark as "temporally misaligned" from an offset sweep. **That was an error: noise-fitting a
0.17-recall signal.** Direct indexing check settles it — the reference model sidecars map 1:1 onto our
segments: seg NAMES match exactly (0 unmatched), and every segment's sidecar max frame index = our
game.json frame count - 1 (25214 vs 25215, ...), i.e. clean 0-index-vs-count. **No offset, no
per-segment drift.**

**The real finding — the reference model's DETECTOR is itself unreliable on Dahua, so every reference-derived GT is
contaminated.** Same-frame head-to-head (Mark's method: the reference model's detections
vs our candidate dump, verified-aligned global frames — no viewport, no benchmark):
- The reference model emits ~15.8 detections/frame (mean conf 0.13 = mostly junk); 14,899 frames carry a
  high-conf(>0.5) detection, 37% of them OUTSIDE active play (guaranteed FPs — no ball in play).
- Vision-adjudicated: the reference model's confident + temporally-consistent "ball" sits on EMPTY GRASS at conf
  **0.84 and 0.90**, even DURING active play (frames 61072, 77768) — the far-side Dahua ball is near-
  invisible, so the reference model locks onto grass/texture artifacts. Our detector correctly did NOT fire there.
- So the low "recall/agreement" (candidate-set-contains-reference-ball R5m .15) is partly US being
  RIGHT (not matching the reference model's hallucinations), not a detector deficit. The tier-B viewport
  benchmark is built from these same reference-model detections -> same contamination.

**Conclusion.** (1) The angular-norm wash (Result 1) stands — it's a RELATIVE native-vs-norm A/B
against the same GT, so "no improvement" holds even though the absolute numbers are contaminated.
(2) We CANNOT evaluate our detector's true Dahua quality with existing data: both reference-derived GT
sources are unreliable because the reference model itself fails on Dahua. (3) The ONLY path to a real Dahua
answer is a small HUMAN far-label set on Dahua active-play frames (same tool as the Reolink sets).
Dahua stays Reolink-minority ([[reolink_primary_dahua_artifacts]]); invest in Dahua labels only if
Dahua support becomes a priority. (Head-to-head artifacts are in the private archive.)

## EXP-BALL-35b: restart-spot priors — end-line exits re-enter at the goal kick / corners (2026-07-09)

**Trigger:** Iron's OOB stretches are long retrievals past the END line (-300..-500 px) where the
crossing pin is too naive — the rules place the restart at the goal area or corner arc, not the
crossing. `_restart_spots`: end-line crossings (edges 4->5 / 9->0 of the 10-point outline) expand
the pin to {crossing, goal-kick spot (mid-end-line + 6 m infield), both corners}; re-entry scores
against the NEAREST spot. Touchline exits keep the throw-in crossing. Test: goal-kick re-entry far
beyond the crossing cone beats a mid-field distractor.

**Held-out A/B (champion v5 stack):**

| game | oob off | crossing pin only | pin + restart spots |
|---|---|---|---|
| Iron bench-h | .571 (10 w) | .587 (10 w) | **.595 (9 w)** — first Iron window fixed; near -.07 |
| Spc bench-h | .782 (23 w) | .839 (18 w) | .823 (18 w) |

**Conclusions:** spots are the rules-correct design and win on the game they target (Iron); they
give back ~.016 on Spc vs pin-only (extra spots occasionally bonus a wrong re-entry near corners).
Adopted (principled over per-game tuning — refine later with crossing-to-corner distance gating if
the render shows it). Iron's near-band regression under OOB remains the open thread — its 9
remaining windows are near-band losses where the pin competes with genuine near play.

## EXP-BALL-35: out-of-bounds state — exit-crossing pin + free boundary wait; Spc benchmark .782 -> .839 (2026-07-09)

**Trigger (Mark):** 23/31 adjudicated loss windows had the ball OUT OF BOUNDS — and the detector mask
has zero margin on near/side lines, so the ball is architecturally invisible there. His physics: the
ball leaves with velocity (extrapolate the crossing), MUST return (rules), and returns NEAR where it
left (throw-in at the crossing). Measured on held-out GT (n=4 measurable exits): re-entry within
7.4-11.5 m median (p90 15 m) of the extrapolated crossing after 7-20 s; re-acquisition latency at
re-entry ZERO frames in 12/12 measurable cases; exits seen 7/11.

**Implementation (`oob_w`):** at miss entry, if the exit ray crosses the polygon (or the exit hugs
the line), pin the expectation at the boundary crossing; waiting there is nearly free (miss-to-miss
trans 0.1 vs 0.6 — a throw-in wait is correct behavior, not a guilty miss); re-entry inside a
slow-growing cone (8 m base, 20 m cap — from the measurements) gets the cone bonus. Behavior test:
bright mid-field distractor during the dead time cannot steal the track.

**Held-out A/B (champion v5 + phys 5 + bridge 2 + static 2 + pnone):**

| game | oob=0 | oob=2 |
|---|---|---|
| Spc bench-human | .782 (23 windows) | **.839 (18 windows)**, near .672->.789, cov .58->.65 |
| Iron bench-human | .571 (10 windows) | .587, far .466->.500, near -.05, teleports 258->346 |

**Conclusions:** clear win on Spencerport (5 windows fixed outright, biggest single-change benchmark
jump of the project); mixed-positive on Irondequoit — its OOB stretches are long retrievals far past
the end line (measured -300..-500 px), where a crossing pin is too naive: needs the RESTART-SPOT
priors (goal-kick box / corner arc) from the plan's ball-state design, plus its 4 lost-before-exit
windows are aerial/fast-exit territory. oob_w=2 adopted into the champion config.

## EXP-BALL-34: LOGO variance — v5 is corpus-wide, no game carries it, no game harms it (2026-07-08)

**Method:** 15 leave-one-game-out retrains (full v5 recipe: 14 supervision sets each, size_ratio
knocked out), each evaluated on both held-out eval dumps (learned argmax + champion tracker replay,
pnone x1.0 / bridge 2.0).

**Results (across the 15 drops):**

| metric | mean ± std | min–max |
|---|---|---|
| Spc argmax FAR | .428 ± .010 | .412–.452 |
| Spc argmax NEAR | .372 ± .027 | .333–.422 |
| Spc tracker FAR | .496 ± .021 | .457–.540 |
| Iron argmax FAR | .606 ± .086 | .364–.727 |
| Iron tracker FAR | .586 ± .060 | .500–.700 |

**Conclusions:**
1. **Gate PASSED.** No drop collapses held-out performance; Spencerport far argmax varies by ±1%
   (std .010) across all 15 drops — the far signal is distributed over the whole corpus.
2. The visible variance sits exactly where GT is thinnest: Iron's eval dump has only 11 far / 16
   near GT frames, so one frame = ±.06–.09 — instrument granularity, not supervision fragility.
   (Mark's 270 new Iron labels fix this panel for future whole-game LOGO.)
3. Largest single-game effect: dropping lakefront0607 dents Iron far argmax (.364 vs .606 mean) —
   a 3-frame swing, noted but not overclaimed. No game is harmful; none is irreplaceable —
   consistent with the flattening v4→v5 gains: supervision scaling is near its plateau, remaining
   gap lives in the tracker/ball-state layer.

**Data:** `G:\ballresearch\selector\logo.log`.

## EXP-BALL-33: viewport instrument CALIBRATED — 9 human-adjudicated windows, bimodal and decisive (2026-07-06)

**Method:** contiguous stride-8 span sets on held-out Spencerport (`spans` criterion; eval-only, never
trains), windows mined from the reference model's own telemetry, Mark labeling same-day (360 span labels total).
Metric = ball-in-viewport ELLIPSE (source px, half 1200x500 around the sidecar center) — raw far-band
meters are projection-noise-dominated and were retired after a vision check (EXP-BALL-32 note).

| window (how mined) | ball-in-viewport | reading |
|---|---|---|
| fast-pan excursion x2 (viewport speed >12x median) | 0.07 / 0.00 | LOSS (chasing) |
| "normal" pan speed (turned out far-side play) | 0.14 | LOSS (far blindness) |
| near-aimed, gentle pan x2 (viewport y high) | 0.00 / 0.00 | LOSS — **tracking the assistant referee** (vision-verified) |
| viewport follows own dets, static ball | 1.00 | success (trivial) |
| same, partial | 0.47 | partial tracking |
| **+ motion floor >=60 m det travel x2 (Mark's fix)** | **0.94 / 1.00** | success, DYNAMIC (med offset 228-635 px) |

**Conclusions:**
1. The metric is **bimodal**: >=0.9 when the reference model demonstrably tracks (static or dynamic), <=0.15 in
   losses; a genuine partial reads mid. T3 window semantics: agree >= 0.9 both-tracking, <= 0.15 loss.
2. Sampling the reference model's behavior on Spencerport found loss modes EVERYWHERE the telemetry looked
   interesting: fast-pan chases, far-side blindness, and a 16 s referee-follow. Its own VIEWPORT is far
   weaker than its detections (the dets->OUR tracker bar is 0.809 far / 0.845 overall) — the viewport-vs-viewport
   product comparison is a lower bar on this game than detection metrics implied.
3. Mining lesson (Mark): "viewport follows own detections" self-selects parked balls; add a detection
   PATH-LENGTH floor to find dynamic-tracking windows. The two found (250-270 m travel, 0.8-0.96
   self-consistency) adjudicated 0.94/1.00 — they double as must-match windows for our system.

**Data:** `spc_{eval,agreement,true_agree,dynamic_agree}_spans` label sets; consolidated into
Spencerport ball_labels.jsonl (eval-only). Integration run auto-fires on the Spencerport fullgame dump
(`selector_integration_run` task) with `replay_fullgame` + selector_v4.pt.

## EXP-BALL-32: physics-based transitions — full-game teleports 1328 → 18 at no accuracy cost (2026-07-06)

**Trigger (Mark):** "base it on physics — velocity + gravity predict where the ball comes down."
Built two layers (code tags: bridge v1 + 31b):
1. **Ballistic landing cone:** miss entry captures the exiting path's velocity (backpointer step,
   >= 0.8 m/f to trust, capped at flight speed); re-entry inside ``exit + v*airtime`` (cone widening
   0.4 m/f of airtime) gets 0.75*bridge_w bonus vs 0.5 for the direction-blind rate band. Unit test:
   two landings at identical rate — only the cone lands ahead.
2. **Physical transitions (`phys_sigma_px`):** full-game diagnosis showed the track NEVER missed —
   legacy budgets scale with the stride gap (25 m/f × 8 = 200 m) so candidate hops were nearly free
   (Chili: 0 miss entries, 1328 raw teleports; the aerial machinery never engaged; the eval-dump sweep
   was blind to all of this because its GT spans are too short to contain a flight). Physical mode
   prices hops with a REAL ball-speed ceiling (2.5 m/f) + depth-dependent measurement noise (px jitter
   through the local homography Jacobian — measured: ~0.02 m/px near, ~0.13 m/px at the far line, so
   far GROUND jitter is meters, not tens of meters; the huge far excursions are AIRBORNE projections,
   which now route through the miss/bridge state).

**Full-game A/B (Chili, hand-tuned emission, 587 human labels):**

| config | human-R15 | raw teleports | miss frames | fragments |
|---|---|---|---|---|
| legacy | .494 | 1328 | 0 | 161 |
| phys σ=5px | .479 | 22 | 5 | 158 |
| phys σ=5px + bridge 1.0 | .475 | 18 | 0 | 156 |

**Conclusions:**
1. Physics removes 98.6% of raw-path teleports at ~no R15 cost — the raw path becomes render-plausible,
   and the ~18-22 remaining fast events match the human-adjudicated count of REAL launches (~17
   teleport anchors on this game). The transition model now agrees with the human.
2. **Identity is unchanged (.48-.49)** — WHICH object the track holds is the EMISSION's job, and this
   A/B ran the hand-tuned emission. The integration that matters next: learned selector emission ×
   physical transitions × bridge on FULL games. Needs net persistence + a fullgame-replay mode in the
   harness — scheduled with the 15-game retrain (marathon completes tonight).
3. The stride-scaled legacy budget is a bug-shaped design: keep physical mode for all full-game work;
   eval-dump sweeps must re-tune (their spans never contain a flight, so bridge/cone effects are
   invisible there — EXP-BALL-31's gains came from rate-band shaping alone).

**Code:** `d189ecf` (cone), `2783df0` (physical transitions). Data: this table from the server inline
A/B (Chili fullgame dump + consolidated labels).

## EXP-BALL-31: aerial bridge v0 — flight-consistent miss re-entry lifts held-out FAR +0.07..+0.20 (2026-07-06)

**Hypothesis (from EXP-BALL-30):** making the miss state position/time-aware — re-entry at a
flight-consistent rate gets a bonus, faster-than-flight re-entry a quadratic penalty — lets the track
bridge launches instead of parking near the launch point, without the globally-loosened teleport gate.

**Method:** `rerank()` miss state now carries the frozen exit position + missing duration (greedy
backpointer approximation, no state blow-up). `bridge_w=0` = exact legacy. Unit test: launched ball
lands far upfield vs a brighter phantom at the launch point — legacy takes the phantom, bridge lands
with the ball. Replay sweep on both held-out dumps (v3 supervision net; learned emission, hand terms
off): w × {flat miss 0.5/0.9, pnone×0.5/1.0} × bridge {0, 1, 2}.

**Results (FAR R15, br=0 → best bridge, matched config):**
- Spc: miss=0.5 .526→**.598** · miss=0.9 .492→**.583** · pnone×1.0 .442→**.580**
- Iron: miss=0.9 .500→**.700** · pnone×0.5 .500→**.700**
- Best ALL rows: Spc w=2 miss=0.5 br=1.0 **.550** (was .506); Iron w=1 miss=0.5 br=0 .538 vs
  br-rows trading ALL for far. NEAR is the tradeoff: Spc near drops up to −0.19 on some bridge rows
  (the bridge re-enters far more eagerly; near excursions get bridged too). br=1.0 is the sane default;
  br=2.0 over-bridges.
- **Learned p_none miss costs ≈ neutral in v1** (none supervision is sparse: 439/26k frames) — keep the
  plumbing, revisit when none-volume grows.
- Caution: Iron LEARNED argmax far swung .727→.364 across supervision versions (n=11 far GT — small
  sample + near-heavy new gold). The tracker+bridge held far at .6–.7 regardless. LOGO at 15 games will
  say whether the argmax swing is noise or a near/far training tradeoff.

**Conclusions:** the aerial bridge is the first tracker-side change that moves held-out far R15 while
leaving the candidate ceiling untouched; it directly addresses the human-adjudicated failure mode
(parking through flights). Next: direction-aware bridge (launch velocity cone, not just rate), then the
full candidate × ball-state Viterbi (§3b) with out-of-frame ballistic coast.

**Code:** `4c5694f` (reranker bridge + kill_test `--bridge-w`/`--pnone-scales`).

## EXP-BALL-30: track-audit adjudication — labels vindicated; "teleports" are AERIAL balls the tracker fumbles (2026-07-06)

**Method:** label-queue builder `--criteria diverge` (builder since removed; track-audit sets, Mark's design): per game, flag
(a) human-label-vs-track disagreements >10 m, (b) raw-selection world jumps >2.5 m/frame (`teleport`),
(c) sustained miss runs — each with ±2 dump-step context frames; hint marker = the track's own position.
Mark labeled 3 full games (Chili, Pittsford 05.07, Lakefront) + 2 partial. Adjudication = meters between
his fresh click and the track position, per signal type.

**Results (fresh-click vs track, 'ball' frames):**

| game | diverge: track-on-ball / med err | teleport: track-on-ball / med err |
|---|---|---|
| Chili | 0.06 / 61.5 m | 0.18 / 34.4 m |
| Pittsford 05.07 | 0.06 / 43.9 m | 0.18 / 22.5 m |
| Lakefront | 0.00 / 53.8 m | 0.16 / 50.8 m |

**Conclusions:**
1. **Label quality vindicated:** on disagreement frames Mark's re-clicks land back on his original
   positions — the track is the one 40–60 m off (~95% of disagreements are TRACK faults). Human gold
   can be trusted at weight ×20.
2. **Mark's read from labeling: most flagged "teleports" are AERIAL balls** — the ball leaves the
   camera's vertical FOV and re-enters far upfield. The jump is real motion, not a distractor switch.
   AND the track handles those windows badly (~82% of teleport-window frames have the track >10 m off):
   it parks on the launch point / a distractor during flight and re-acquires late. This is EXP-BALL-11's
   "impossible 67 m jumps" adjudicated by a human: state-blindness, not detection failure.
3. **The aerial ball-state (plan §3b) is promoted to the top tracker lever.** Concrete v0 to test on
   cached dumps via the replay harness + continuity metric: a "relaunch" transition — long jumps whose
   direction/magnitude are consistent with the pre-gap velocity (launch cone) get reduced cost, instead
   of one global loosened teleport gate. Then: out-of-frame ballistic coast + re-acquisition cone.
4. These windows are exactly where reference supervision is BLANK — Mark's clicks there are the only supervision that exists. The diverge-set
   loop (label → consolidate → rebuild → retrain) is the mechanism to keep filling them.

**Data:** `D:/training_data/far_label/*__diverge/labels.json`; supervision rebuilt (Chili gold 386,
Lakefront 302, Pittsford 417+). **Code:** `353291b`, `5389b76`.

## EXP-BALL-29: selector v2 at 8-game scale — far GO bar cleared once two train/eval feature mismatches were fixed (2026-07-06)

**Hypothesis:** The kill test's NO-GO was a supervision-volume problem (EXP-BALL-24 re-open conditions):
at ~26k frames / 942 gold / 333 none, the listwise selector should transfer.

**Method:** 8 marathon fullgame dumps (stride 8) + selector-label supervision → the selector trainer
(now accepts fullgame dirs; held-out guard added). Eval on `cands_{spc,iron}_hn2.pkl` (stride 4), decomposed.

**Run 1 was poisoned by two train/eval mismatches (both caught by inspection before trusting results):**
1. **Stride:** `cont_*` features measured meters-per-DUMP-STEP — stride-8 train vs stride-4 eval = 2×
   systematic shift on the window family. Fix: `build_features(ef=...)` normalizes to meters-per-FRAME
   (cap 6 m/f), stride-invariant by construction + regression test.
2. **size_ratio:** fullgame dumps carry no sizes (constant 0 at train); eval dumps have real sizes on all
   36k rows. Fix: feature dropped on BOTH sides (`feature_mask` now takes single features;
   `--knockouts sweep <extras>`) until size_px is wired into the dump path.

**Result (fixed run, LEARNED argmax vs raw argmax; raw = Spc N .467/F .264, Iron N .188/F .273):**

| knockout | Spc argmax N/F | Iron argmax N/F | best replay-tracker FAR (Spc / Iron) |
|---|---|---|---|
| none (13 feats) | .322 / **.442** | **.375 / .727** | .526 / **.800** |
| −score | .356 / .388 | .188 / .364 | .498 / .600 |
| −persistence | .333 / .385 | .312 / .455 | .489 / .800 |
| −geometry | .300 / .436 | .375 / .455 | .540 / .700 |
| −window | .367 / **.485** | .250 / .727 | .620 / .700 |
| −frame | .311 / .430 | .375 / .636 | .521 / .700 |

**Conclusions:**
- **The stride fix, not more data alone, unlocked far transfer**: far argmax +0.18 (Spc) / +0.45 (Iron)
  over raw — the +0.15 far GO bar is met on BOTH held-out games. Volume also matters: same harness on the
  same-family features failed at 2-game scale.
- **Score family is the main carrier** (biggest drop when removed, val loss 1.61→2.28). Geometry no longer
  venue-overfits at 8-game scale (kill-test v1's knockout verdict reversed by venue diversity).
- **NEAR is the open problem**: Spc near argmax .322 vs raw .467 — the learned prior actively demotes near
  balls the raw score already ranked #1. Iron near improves (+0.19). Suspects: far-biased gold (all
  far-label sets), reference-weight flatness, no near-specific features. Replay-tracker near collapses in
  spots (−window Spc N .122) — the window family is what keeps near coherent.
- Emission-only replay (alpha=0, static_w=0, hand terms off) is not yet at the production hand-tuned
  SELECTED bar on Spc far (.526 vs .61 aggregate) but beats it decisively on Iron far (.80). Proper
  comparison needs per-game hand-tuned rows on the same dumps + miss_costs/anchor integration.

**Next:** near-band supervision (near gold / band-balanced loss), hand-tuned-vs-learned per-game baseline,
`-log p_none` miss_costs + kickoff anchors in the replay, LOGO variance, retrain at 15 games when the
marathon lands.

**Data:** `G:\ballresearch\selector\v2_train.log` (+ `v2_train_run1_stridebug.log`); supervision
`sel_labels_*_full.json` (8 games). **Code:** commits `0390627`, `49a4c68`.

## EXP-BALL-28: soft in-field prior (± airborne dome) — NO effect on the tracker (2026-07-04)

Mark asked whether the field polygon eliminates off-field near distractors, and whether
out-of-polygon far detections might be AIRBORNE balls. Facts + test:
- The detector input is already hard-masked to polygon + 400 px far margin (kept open on purpose:
  cropping at the far line dropped ~1/3 of very-far GT — airborne/far-corner balls sit above it).
- EXP-BALL-17 showed a HARD in-field gate does nothing (0.24→0.24, distractors are in-field). Static
  mining (EXP session 07-04) showed hn2's leaked statics cluster in the far-margin/edge zones — so
  re-tested with a SOFT support cost (w=2.0, margin 120), with and without a 400 px airborne dome
  carve-out (`sweep_tracker` rows `strong +support`, `+support+dome`), on both hn2 held-out dumps:
  **identical to baseline on every metric, both games.** `static_persistence` already keeps the
  Viterbi PATH off those objects; their damage is to per-frame RANKING (argmax/selector), not the
  smoothed track. Rows kept in the sweep for future candidate regimes.
- The airborne thread stays live as designed (§3b aerial ball-state): EXP-BALL-11's "impossible
  67 m jumps" are ground-plane projections of flying balls; the concrete follow-up is an ARC-FIT
  feature (quadratic y(t), linear x(t) over the symmetric dump window — gravity-consistency) as
  selector evidence + dome-zone flying-ball rescue. Slotted for the ball-state phase.

## EXP-BALL-27: hn3b (mined, 2 epochs) — ALSO below hn2; the fine-tune lever is closed (2026-07-04)

`hm_reolink_hn3b` = resume hn2 + mined store + **2 epochs**: held-out Spc best SELECTED far
**0.624** (a1.0/mj40) vs hn2 0.703, near ceiling recovered to 1.0 but far ceiling 0.939 (−0.019);
Iron far 0.636 vs 0.727. Combined with EXP-BALL-25/26: EVERY warm-restart fine-tune variant
(8ep plain, 8ep mined, 2ep mined) lands BELOW the hn2 checkpoint on held-out, while mining only
ever helps relative to its epoch-matched control.

**Conclusions (hn series closed):**
1. **`hm_reolink_hn2` is the production detector checkpoint.** Do not warm-restart fine-tune it
   again on this corpus — the recipe is net-negative regardless of added negatives or epoch count.
2. Mined negatives are kept in the store (they demonstrably counteract overfit); their right use is
   the next FULL training run, not a fine-tune.
3. Remaining within-corpus detector lever: **Dahua supplemental joint training** (camera-balanced,
   warp-normalized — the original v4 cross-camera design; ~50 games / many venues never yet used).
   Remaining eval lever: more held-out labels (sets queued for Mark, candidate overlays injected).

## EXP-BALL-26: first TRUE mined-negatives round — mining is real but the 8-epoch recipe cancels it (2026-07-04)

**Run:** `hm_reolink_hn3` = resume hn2 + 8 epochs on the store WITH +2,391 mined hard negatives
(fixed miner; 14 games, 51–228/game; crops vision-gated: linesman-with-flag, spectator clusters,
player heads, goal-mouths, sideline clutter — the intended distractor taxonomy). Minimal pair vs
`hm_reolink_hn2ep8` (identical but NO mined crops; both stores also carry the 4× human-crop
oversampling, which hn2 itself predates).

**Held-out Spencerport three-way:**

| metric | hn2 (peak) | +8ep control | hn3-true (mined+8ep) |
|---|---|---|---|
| ceiling ALL / far / near | 0.964 / 0.958 / 0.989 | 0.948 / 0.936 / 0.989 | 0.960 / **0.961** / 0.956 |
| score-argmax near / far | **0.467** / 0.264 | 0.222 / 0.236 | 0.289 / 0.248 |
| best SELECTED ALL / far | 0.60 / **0.703** | 0.545 / 0.624 | **0.614** / 0.691 |

Irondequoit: hn3 strong-config far 0.727 (= hn2). Val recall flat ~0.40 throughout (still blind to
all of this — EXP-BALL-25's val≠held-out caution again).

**Read:** (1) **Mining works** — vs the clean control it recovers far ceiling (+0.025), far SELECTED
(+0.067), near argmax (+0.067). (2) **The 8-epoch fine-tune destroys roughly what mining earns** —
net vs hn2 is a wash on far and a clear near-argmax regression. The mined fraction is 3% of the
store; 8 epochs of the other 97% re-overfits.

**Next (launched 05:52): `hn3b` = same mined store, 2 EPOCHS.** hn3b far SELECTED > hn2 0.703 ⇒
mining iterates with short fine-tunes (and possibly mined-crop upweighting); hn3b ≈ hn2 ⇒ the
detector is venue-limited at the current corpus and VENUE DIVERSITY becomes the primary lever (the
long-standing data-scaling diagnosis).

## EXP-BALL-25: hn1/hn2 mining NEVER RAN — gains were epochs; epochs-alone has now PEAKED (2026-07-03)

**Discovery (from the logs, while relaunching round 3).** `hn_mine.log` and `hn2_mine.log` both end in
the same crash: `AttributeError: 'dict' object has no attribute 'append'` — the miner assumed the
old bare-list `index.json` while the store has the `{"summary","items"}` form. **Zero mined hard
negatives ever entered `crops_reolink`** (exactly 1 orphan `*hardmine*` .npy exists, from today's
crash). CORRECTION to EXP-BALL-18/19/22: the "hard-neg" gains (near argmax 0.244→0.378→0.467, Spc
far ceiling →0.958) were produced by **+8 training epochs per round** (hn2 additionally trained with
the +1,526 human crops appended by the dict-aware `build_human_crops`, store 76,875→78,401). Miner
fixed (`load_index`/`save_index`, both forms, round-trip-tested; commit 8b948bd).

**Epochs-only control (accidental but clean): `hm_reolink_hn2ep8`** = hn2 + 8 more epochs on the
UNCHANGED store (tonight's first chain ran with the still-broken miner). Held-out Spencerport vs hn2:

| metric | hn2 | hn2+8ep control |
|---|---|---|
| ceiling ALL / far | 0.964 / 0.958 | 0.948 / **0.936** |
| score-argmax near / far | 0.467 / 0.264 | **0.222 / 0.236** |
| best SELECTED ALL / far | 0.60 / 0.703 | 0.545 / 0.624 |
| near med-rank | 6 | **11** |

**The epochs lever has peaked at hn2 and is now degrading** (held-in Cleveland val recall stayed
~0.40 — val does not track held-out; known caution, now quantified). Artifacts renamed
(`hm_reolink_hn2ep8`, `cands_*_hn2ep8.pkl`, `sweep_hn2ep8.log`).

**True round 3 (first honest mined-negatives run) launched 22:51** from the fixed miner
(`selector_hn3_chain`, same recipe: resume hn2 + 8 epochs, only difference = mined crops in the
store). Clean A/B against BOTH hn2 (the peak) and the epochs control: hn3 > hn2 ⇒ mining is a real
lever; hn3 ≈ control ⇒ the detector lane is data-limited ⇒ venue diversity becomes primary.

## EXP-BALL-24: selector KILL TEST — NO-GO at 2-game supervision; depth-cal rescoring a wash (2026-07-03)

**Setup (the pre-registered Phase-1 gate for the learned-selector bet).** Selection-level
labels on 2 training games (Cleveland 505 + Chili 778 frames). Training
labels: labels from a reference model, with human labels overriding them.
Listwise net (14 context features, softmax over 24+none), evaluated on the held-out hn2 dumps.
**GO required: learned argmax ≥ +0.15 over raw argmax on far AND near, BOTH games.**

**Result: NO-GO.**

| game | raw argmax (near/far) | LEARNED argmax (near/far) | best learned-emission tracker (far) | hand-tuned tracker (far) |
|---|---|---|---|---|
| Spencerport (n=420) | 0.467 / 0.264 | **0.300 / 0.294** (−0.17 / +0.03) | 0.29 | **0.703** |
| Irondequoit (n=27) | 0.188 / 0.273 | 0.375 / 0.455 (+0.19 / +0.18) | 0.60 | 0.727 |

Training never fit well (val CE ~1.9 ≈ choosing among ~7; no early stop in 60 epochs). Notable: the
training windows carried **0 none-labels and 0 gold** (the games' human labels fall outside the
dumps' 6,000-frame GT spans), and the label mass is far-biased — consistent with the near
degradation on Spc.

**Knockout diagnostics (the useful part):**
- knockout **score** → far collapses (Spc 0.215): the score family carries most of the signal.
- knockout **geometry** → far IMPROVES on both (Spc argmax 0.294→0.376, Iron 0.455→0.636): at
  2-game scale the depth/infield/size features are venue-overfit noise — the red-team's watch-item
  confirmed empirically.
- window/persistence/frame knockouts ≈ wash at this scale.

**Depth-calibrated confidence replay (B-lever 2, `sweep_tracker` DEPTH-CAL rows):** re-scoring
candidates by score-percentile-within-depth-band: Spc argmax far +0.03 / near −0.11, tracker far
0.636 vs 0.682 raw; Iron tracker far 0.636 vs 0.727 raw. **Wash-to-negative** — the raw sigmoid is
saturated, so percentiles recover no ordering information. Calibration must come from the detector's
TRAINING (which hard-neg rounds demonstrably do: hn2 near argmax 0.30→0.467).

**Decisions.**
1. Per the pre-registered branch: **B-track is now primary** — hard-neg round 3 launched
   (`selector_hn3_chain`: mine with hn2 → fine-tune → dump both held-out → sweep; first live run of
   the segment-decode miner).
2. The learned selector is NOT dead-and-buried — Iron's +0.18/+0.19 and the score-knockout collapse
   show a learnable, transferring signal exists — but it goes back on the shelf until the
   supervision is materially better: full-game dumps (not 6k windows), many more games, none-labels
   + gold overlay in-window, and geometry features dropped until venue count supports them. Do NOT
   re-run the same 2-game test expecting different results.
3. Keep: the harness (features/net/labels/kill CLI), per-frame `miss_costs`, kickoff `anchors` —
   all integration-ready when (2) is revisited.

## EXP-BALL-23: viewport-loader alignment audit — PASS, viewport math unblocked (2026-07-03)

**Why.** EXP-BALL-16 flagged all app-viewport comparisons as untrustworthy (loader misalignment
suspected). The selector iteration's acceptance protocol (T3) is a mathematical our-viewport-vs-
app-viewport comparison, so alignment had to be established first.

**Method.** Box-scratch `G:\ballresearch\selector\viewport_audit.py`: sample the converted camera-framing file
rows at 25/50/75% of a game; composite (a) the source panorama cropped at the sidecar `(x,y)` with a
crosshair vs (b) the reference-rendered video frame at the same global index (and at candidate trim
offsets). Vision-verified panel-by-panel.

**Results.**
- `flash__2024.05.01_vs_RNYFC_away` (Dahua, main-dir `-once-processed.mp4`): **3/3 pose-exact** —
  same instant, crosshair on the framed action. `(seg,f)→global` mapping + pan-center semantics RIGHT.
- `heat__2026.05.31_vs_Spencerport_gold_2_away` (Reolink, render in the upload subdir): tested offsets
  {0, 1162}: **3/3 match at offset 0** (e.g. g=60426: AR in red + identical spectator poses in both
  panels); offset 1162 clearly a different moment. So the sidecar is already on the combined/global
  axis and the subdir render aligns 1:1 — it was made from the UNTRIMMED raw (10.6 GB ≈ combined);
  the far-label +1162 trim belongs to the YouTube upload only, NOT the render.

**Verdict: viewport comparisons are trustworthy** on both the main-dir and subdir-render layouts
(cv2 frame seek verified pose-exact at sampled frames). Composites: `G:\ballresearch\selector\
vp_audit_{rnyfc,spc}\*.jpg`.

## EXP-BALL-22: RANK diagnostic + hn2 read-off — the ball is present but DEEPLY buried (2026-07-03)

**Question.** (a) When selection misses, is the GT ball ranked 2–5 by score (a context re-ranker can
fix it) or 11+/absent (the detector buries it)? (b) Did the 2nd hard-negative round (`hm_reolink_hn2`,
dumped 7/2 but never read) move anything? Tool: new `sweep_tracker` RANK section (`rank_table`) — the
GT ball = nearest candidate in meters within R15; report its 1-based score-rank per band, `--rank-only`
for fast replays. (This is the rank script the 07-03 session attempted; the `geometry` API mismatch is
resolved by using `image_to_world`/`expected_ball_diameter_px` exactly as `_ceiling` does.)

**RANK result (epoch-3 human model dumps; GT sets are hard-mined, so ranks are biased hard):**

| game (band, n) | r1 | r2–3 | r4–5 | r6–10 | r11+ | absent | med rank |
|---|---|---|---|---|---|---|---|
| Spc near (90) | 0.12 | 0.12 | 0.10 | 0.23 | **0.42** | 0.00 | 9 |
| Spc far (330) | 0.17 | 0.08 | 0.05 | 0.15 | **0.46** | 0.08 | 10 |
| Iron near (16) | 0.06 | 0.06 | 0.12 | 0.12 | **0.56** | 0.06 | 14 |
| Iron far (11) | 0.18 | 0.27 | 0.00 | 0.00 | 0.45 | 0.09 | 8 |

**hn2 read-off (Spencerport n=420 / Irondequoit n=27):**
- **Ceiling UP, no regression:** Spc ALL 0.936→**0.964**, far 0.918→**0.958**, near 0.989. Iron flat
  (0.926/0.938/0.909).
- **Near ranking improved a lot:** Spc near argmax 0.30→**0.467** (hn1 was 0.378 — still climbing),
  med rank 9→6, r11+ 0.42→0.32. **Far barely moved:** argmax 0.239→0.264, r11+ 0.46→0.44, med 10.
- **Best SELECTED:** Spc far **0.703** (a3.0/mj15/v8), near ≤0.34; Iron far **0.727** (a1.0/mj25/v12),
  near 0.75 @ a0.3/mj15/v8 (n=16, directional). The per-game optimum DISAGREES across games again
  (Spc wants α3.0, Iron α0.3) — the hand-tuned emission is fragile, same as EXP-BALL-20.
- **Confidence-hybrid identical at T=0.2..0.7 on both dumps** — raw sigmoid saturated ≥0.7 essentially
  everywhere (confirms EXP-BALL-19); raw score carries almost no usable confidence signal.

**Conclusions.**
1. On hard frames the ball is in the candidate set (absent ≤0.09) but **rank 11+ of 24 roughly 40% of
   the time** — this is NOT a "rank 2–5, light re-rank" situation. Any learned selector must lift
   deeply-buried candidates on context alone → the Phase-1 kill test (learned argmax ≥ +0.15 both
   bands, both games) is the decisive gate before building on bet (A).
2. **Hard-negative mining (B) is still climbing** (ceiling +0.04 far, near argmax +0.09 over hn1) →
   run round 3; make **hn2 the base detector** for kill-test dumps and future evals.
3. Depth-calibrated confidence is strongly motivated: scores are saturated and carry no cross-frame
   ranking signal (score_norm is per-frame-max anyway).

**Code:** `training/cli/sweep_tracker.py` (`rank_table`, `--rank-only`), `tests/test_rank_diagnostic.py`.

## EXP-BALL-21: raw per-segment decode replaces combined-video decode (2026-07-02)

**Problem.** Extracting crops/strips by sequentially decoding the per-game `combined.mp4` is slow (a
full-game `__hard` set decodes ~88k 7680×2160 HEVC frames — the human-label crop build took ~2h and a
scheduled-task time limit killed it right before the index write) and fragile (a corrupt packet
crashes the whole decode — the Flaitz game produced no far-label set at all).

**Findings (verified, not assumed).**
- `combined.mp4` is a **stream-copy concat** of the raw segments + realigned audio, so a raw-segment
  frame is **bit-identical** to the combined's `global = segment.global_offset + f` (mean-abs-diff
  0.00, incl. across a segment boundary).
- Both the combined and the raw Reolink clips are **VFR** (irregular PTS — half-frame offsets, dropped
  frames), and the raw clips are **GOP=20** (not GOP=1 as an old docstring claimed). So per-frame
  seeking must land on a keyframe and decode forward, indexed by presentation-order PTS.

**Solution.** `data_prep/segment_decode.py::extract_frames_from_segments`: map each wanted global to
`(segment, f)`, per segment build the presentation-order PTS list, seek to the keyframe ≤ each cluster
and decode forward. Corruption-isolated per segment; decodes ~one GOP per label, not the whole stream.

**Validation.** Module: 11/11 frames pixel-exact incl. cross-segment + a consecutive band. `build_far_
label_queue` (tool since removed): Flaitz (which crashed before) now builds 150/150 strips, vision-confirmed clean. `build_
human_crops`: Fairport rebuild matches old crops to ≤10/255 (NVDEC-vs-CPU decoder rounding, not
misalignment — a wrong frame is 30–80). Wired into both CLIs (the label-queue builder since removed).

**Code:** `data_prep/segment_decode.py`, the label-queue builder (removed from the repository), `cli/build_human_crops.py`.

## EXP-BALL-20: cross-game validation (Irondequoit) — generalizes, but the mj40 default was overfit (2026-07-02)

Every labeled Reolink game except Spencerport and Irondequoit 06.15 was in the dataset (Cleveland as validation, the rest training),
so the only clean 2nd held-out game is **Irondequoit 06.15** (held out from this detector; its human-label sets had been training data in the
earlier EXP-BALL-14 recall run, 2026-06-26; n=27 GT in span, so noisy but directional). Dumped with the hard-neg model,
swept:

| config | ALL | NEAR | FAR |
|---|---|---|---|
| candidate ceiling | 0.926 | 0.938 | 0.909 |
| score-argmax (no track) | 0.074 | 0.062 | 0.091 |
| baseline (tight mj6) | 0.296 | 0.188 | 0.455 |
| a0.3 mj40 v20 (shipped) | 0.296 | 0.188 | 0.455 |
| **a1.0 mj15–25 (best)** | **0.481** | **0.312** | **0.727** |

**Validated:** (1) the detector generalizes — Iron ceiling 0.91–0.94 ≈ Spencerport 0.95. (2) Teleport
loosening generalizes — far 0.455→0.727. (3) The tracker adds real value — argmax 0.07 vs tracker 0.48
(opposite of Spencerport, where argmax was competitive — Iron's candidates are noisier, so context matters
more). **Corrected:** the single-game optimum (a0.3, mj40, v20) was **Spencerport-overfit** — on Iron it
gives far 0.455 vs 0.727 at the tighter a1.0/mj25, and **α=1.0 beats α=0.3 decisively** (the hard-neg
detector's scores are now worth trusting). → robust default set to **α=1.0, mj=25, v=12** (Spc far
0.648/near 0.189; Iron far 0.545–0.727/near 0.312). Far cross-validated ~0.55–0.73 (target 0.809 — closer,
not there); NEAR still ~0.19–0.31 (target 0.978) — the open frontier (EXP-BALL-19).

## EXP-BALL-19: hard-neg fine-tune (modest far gain) + near is a TWO-part problem (2026-07-02)

**Hard-neg fine-tune** (the hard-negative miner [removed from the repository] → augment store → `train_v4_heatmap --resume best.pt`,
8 ep; re-dump + re-sweep). Fine-tuned candidates vs original, held-out Spencerport R15m:

| | far (best cfg) | near argmax | near (best tracker) | ceiling |
|---|---|---|---|---|
| original best.pt | 0.618 | 0.244 | 0.222 | far .933 / near 1.0 |
| **hard-neg best.pt** | **0.648** | **0.378** | 0.189 | far .939 / near .989 |

Hard-neg **cleaned the candidates** (old tight-teleport baseline far 0.288→0.597) and **improved near
detection** (argmax 0.244→0.378) — recall held (0.384), ceiling held. Far nudged 0.618→0.648.

**The confidence-hybrid (EXP 3) failed as a near fix:** the detector's top RAW sigmoid score is saturated
(~1.0 every frame), so "trust argmax where score≥T" collapses to plain argmax at all T. Size-consistency
can't separate a near ball from a far distractor either (both are size-consistent at their own locations).

**Near is now a diagnosed TWO-part problem:** (a) **detector near-score** — even argmax hits only 0.378
(ceiling 0.989), so a distractor still outscores the near ball **62%** of near frames; hard-neg helped but
not enough. (b) **global-path tracker** — argmax (0.378) beats every tracker config on near (≤0.189): the
single global-smooth Viterbi sacrifices the minority near-excursions (90 near vs 330 far) to keep the far
track smooth. Neither yields to a config tweak. → the near fix needs a **near-focused detector pass**
(more near GT / near-distractor hard-negs) AND a **non-global-single-path selector** (mode-aware /
per-frame-competitive — the world-model). Far (0.648, target 0.809) is candidate-quality-limited.
Cross-game validation (Irondequoit, held-out) running.

## EXP-BALL-18: the app's "viewport/sidecar" is camera FRAMING, not ball detection — real bar reset (2026-07-01)

Chasing "beat the reference model" needs a valid bar. The converted camera-framing file starts at x=3840,y=1080 = exact
frame-center of 7680×2160 (constant for the first frames) — it's the app's camera **pan center** (frames a wide
region), not the ball. The `<processed>.mp4.jsonl` sidecar `xy` is the same camera-framing signal (R15m
**0.022**, median **53 m** vs GT — a working camera is not 53 m from the ball; it frames a region with
the ball off-center). So BOTH are camera framing, **NOT the reference model's ball detection**, and `load_viewport`'s
"selected ball" docstring is mislabeled. This also finally kills the "0.15 far" premise
(EXP-BALL-08/16) — that number was the viewport too.

**Valid bars (meters vs human GT, held-out Spencerport):**
- The reference model DETECTIONS → OUR tracker: **far 0.809, near+medium 0.978** (overall 0.845) — the real "beat the reference model on detection"
  target (same tracker both sides).
- OUR candidate ceiling: **far 0.933, near 1.0** — above the reference detections' score through our tracker
  (0.809 far): the ball is in our candidates more often than that pipeline finds it; the residual is SELECTION/SCORE.
- OUR detector→tracker now (post teleport fix): far 0.618, near 0.222.

**Targets:** far **> 0.809**, near+medium **≥ 0.978**. The near gap (0.222 vs 1.0 ceiling; even argmax 0.244) is
a detector-SCORE problem — near distractors (players) outscore the near ball. → hard-negative fine-tune
(EXP-BALL-19, running overnight) is the lever for BOTH far and near.

## EXP-BALL-17: the teleport gate was the far-ball selection bug (2026-07-01)

**Setup.** Held-out Spencerport, reference-label `best.pt` (val 0.397), meters-to-human-GT. Built an offline
tracker sweep (`cli/eval_detector --dump-cands` → `cli/sweep_tracker`): cache the 1,501-frame candidate
set once (~40 min decode), then replay `world_model.reranker` under many configs in seconds — the ceiling
is candidate-fixed (the bar), only selection changes. This broke the 40-min-per-hypothesis loop.

**Cheap gates first — both FAILED (as designed to test):** in-field gate = no change (0.24→0.24; the
distractors are IN-field, not off-field). Size-consistency HARD gate DROPPED the ceiling 0.94→0.869
(rejected real balls — the pixel-blob size measure is unreliable near lines/bright patches); a soft size
prior also hurt. → candidate **gating** is not the selection fix.

**The lever = the teleport gate.** The tracker mis-selects though the ball is a candidate 94% of the
time; even NEAR balls fail (0.067, ceiling 1.0), so it's the tracker, not the candidates. Sweep:

| config | ALL R15 | NEAR | FAR | median |
|---|---|---|---|---|
| candidate ceiling (bar) | 0.948 | 1.0 | 0.933 | 2.7 m |
| score-argmax (no tracker) | 0.293 | 0.244 | 0.306 | 60.4 m |
| baseline (mj6 v2.5) | 0.24 | 0.067 | 0.288 | 51.5 m |
| **mj40 v20 (new default)** | **0.533** | 0.222 | **0.618** | **12.6 m** |

The old tight **meters-space** gate hard-excluded the true far candidate (meters are ill-conditioned near
the far touchline — EXP-BALL-11's 82.5%). Loosening it (max_jump 6→40, vmax 2.5→20 per frame) lifts far
R15m **0.288→0.618**, median **51.5→12.6 m**, and the tracker finally beats argmax (0.293). `alpha=0.3`
and `static_w=2.0` stayed best (raising alpha / cutting static both hurt); Kalman marginal-positive;
size & support priors hurt/null. Shipped as the `RerankConfig` default.

**Still open:** (1) far 0.618 < ceiling 0.933 — our candidates are noisier than the reference model's
(reference-dets→our-tracker 0.809 far); cleaner scores (hard-negatives) is the next
far lever. (2) NEAR 0.222 ≪ 1.0 ceiling and ≈ argmax — a single global-smooth path can't cheaply follow
far↔near excursions; needs per-frame trust / mode-aware selection (the world-model). (3) Validate
mj40/v20 across the held-out span before fully trusting the new default (sweep-optimum on one game).

## EXP-BALL-16: detector trained on labels from a reference model + OUR existing tracker (not the viewport) (2026-06-30)

**Hypothesis (Mark).** Our detector is better on far balls (human GT); the reference model is better on near/normal.
Train our detector on labels from a reference model, with human GT overriding them (preserving our far
advantage), so OUR **existing tracker** (fed OUR detector's detections) follows the ball to viewport
tolerance (~10–15 m) everywhere — matching the reference model in normal play, beating it on far.

**GT-grounded diagnosis (the pivotal result).** On **1,880 human far-GT balls** (frames the reference model
loses), scored in meters (diagnostic CLIs, removed from the repository; private archive):

| signal | R15 m | median err |
|---|---|---|
| candidate ceiling (ball in the reference model's detection set) | **0.97** | 0.3 m |
| **existing tracker over the reference-model detections** | **0.766** | 2.1 m |
| our evaluation rule: candidate nearest the app's viewport | 0.10 | — |
| **the app's viewport (camera framing, scored as a point)** | **0.147** | 41.2 m |

So the reference model's detector **finds** the far ball 97% of the time, and the existing tracker over the
same detections reaches 0.77. The app's viewport is a different measurement — camera framing, not a ball
track — and scored 0.15 on these frames (that viewport score was later found invalid — see "The viewport
baseline is BROKEN" below and EXP-BALL-18). **Conclusion:
detection is fine, picking the ball among the detections is what matters, and the existing tracker already
does it.** Dense tracker-vs-viewport agreement across whole games is low (median
13–50 m) because the viewport is a loose camera-centre, not a tight ball track — reinforces the above.

**Method.** Training labels: labels from a reference model, with human labels overriding them.
Training: `build_heatmap_crops` (NVDEC) → HeatmapNet base24. Held-out `heat__2026.05.31_vs_Spencerport`
(545 GT). Crop vision-gate caught 3 label bugs pre-training (warm-up, off-field, Dahua noise).
Reolink-primary first build (2024 Dahua = noisy detection + no GT anchor).

**Result (2026-07-01) — DID NOT meet the goal; the win is a precise diagnosis, not a "beat".**
Reolink build = **76,875 crops / 15 games**. Held-in Cleveland val recall peaked **0.397 @ epoch 10**
then flat → watcher early-stopped at epoch 16. Held-out eval on Spencerport (n=420 GT in the capped
span 6714–12714), R15 m:

| row | ALL | NEAR+MED (n=90) | FAR (n=330) | median |
|---|---|---|---|---|
| **OUR detector → tracker** | **0.24** | **0.067** | **0.288** | 50–65 m |
| the app's viewport (camera framing) | 0.026 | 0.044 | 0.021 | 57–66 m |
| Reference model dets → OUR tracker | 0.845 | 0.978 | 0.809 | ~3 m |
| OUR candidate ceiling | 0.948 | 1.0 | 0.933 | ~3 m |

**Read (honest):**
1. **OUR detector→tracker fails** (R15m 0.24, median 51 m) — the pipeline does NOT follow the ball. Goal not met.
2. **The viewport baseline is BROKEN** (R15m 0.026, median 57 m; within 5 m only 0.2% — not a
   credible number for a shipping product). Our viewport loader is misaligned
   (frame-index or coordinate/scale). So "0.24 > 0.026" beats a broken baseline — **meaningless**. This
   also discredits the earlier **"0.15 viewport far bar"** (EXP-BALL-16 above): same viewport-extraction
   artifact + cherry-picked frames. **Do not trust any viewport comparison until the loader is audited.**
3. **Trustworthy (viewport-independent) diagnosis:** our detector SEES the ball (ceiling 0.95, near 1.0),
   our tracker WORKS (the reference-model dets → our tracker 0.85), but **our detector → our tracker = 0.24**. The
   gap is **SELECTION**: our detector emits the ball among top-k=24 peaks *plus* many confident
   distractors (the reference model emits few, ball-focused), and the Viterbi tracker locks onto a smooth distractor
   trajectory. Tell-tale: NEAR (0.067) is WORSE than FAR (0.288) — a ball-following tracker would ace big
   near balls; ours is stuck on distractors regardless of ball position.

**Next (the real lever): candidate quality, not epochs.** Suppress distractors / calibrate peak scores /
tighten top-k so the tracker can pick the ball from our peaks (it already can from the reference model's). Separately,
**audit the viewport loader** before believing any viewport number. Detector + tracker are both
sound in isolation — the join is the whole problem.

Supersedes the far-weight dead end (EXP-BALL-13/14) and the world-model-reranker plan; the lever was
never loss-weighting or a bespoke re-ranker — it was giving the existing tracker good detections.

## EXP-PHASE-18: parent event-tap phase anchors — GT simulation validates + hardens (2026-07-02)

**Goal (Mark):** parents already tap Kickoff/Halftime/2nd-Half/Final-Whistle in moment-tagger
(`EventSyncPrompt` → `sync_anchors`). Consume those as human anchors to narrow the phase boundaries —
especially KO/END, the detector's weakest — but robustly, since parents mis-tap. Trust model: a lone/
scattered tap is the LOWEST-quality signal; ≥2 parents agreeing within 10s are a TRUSTED consensus.
Fetch gated on TTT login (a TTT feature). PR #101.

**Design:** `event_tap_anchors.build_anchors` clusters taps per boundary (≥2 within `CLUSTER_WINDOW_S`
= high confidence at the cluster median, outliers excluded; else low). `fuse_phases(anchors=…)`
reconciles: HIGH snaps to a whistle within `ANCHOR_SNAP_SEC` (that whistle IS the event) or, for a
weak (symmetric-prior, no-whistle) KO, direct-fills it; LOW only snap-fills a weak boundary. No-op
when `anchors=None`, so the validated scorecard is byte-identical.

**Method:** no real parent taps exist for the historical GT games (parents tag live games; these were
tagged by Mark), so validate by SIMULATION — `training/data_prep/phase_anchor_eval.py` synthesizes
realistic taps at the true boundaries (reaction lag + jitter) under 5 scenarios and re-fuses WITH vs
WITHOUT anchors, scoring |err| vs human GT across 38 aligned GT games (misaligned excluded, as
phase_eval).

**Result (mean boundary error, s):**
- **trusted_cluster: 155.0 → 101.5 (−53.6)** — **kickoff 262.4 → 97.4 (−165), 17/38 improved, 0 worse**;
  ALL worse=5/152, max regression **+2s** (snap jitter).
- **lone / scattered / wrong_kickoff: 0 changed, 0 worse** — low-quality + mis-labelled taps are inert.
- confidently_offset (contrived: 3 parents all agree but ~40s off): −38.8 net, but 14/152 worse
  (max +52s).

**Failure found + hardened (the sim's payoff):** an early version snapped a "kickoff" tapped at the
2nd-half time to the wrong whistle — **KO 119s → 3235s**, a catastrophe the unit tests missed. Added a
STRUCTURAL-SANITY guard (an anchor may not cross its neighbouring boundaries) + CORROBORATION (an
uncorroborated high cluster can't move a confident boundary). Both verified by re-run: wrong_kickoff →
0 changed. Dropping the weak-KO direct-fill (to also zero-out confidently_offset) was tested and
reverted — it collapsed the real KO win from −165s to −29s, i.e. the win comes from correctly filling
KOs the detector had no whistle for.

**Conclusion:** validated — trusted clusters materially improve KO with no meaningful regression, bad
taps are safe. Residual: `confidently_offset` is net-positive but not zero-regression; it needs an
unrealistic input (agreeing parents saw the same event), so accepted as a known edge. Merged (#101);
anchors default off / TTT-login-gated.

## EXP-PHASE-16: combined-video KO — strategy sweep hits a signal ceiling at 9/14 (2026-07-01)

**Goal (Mark):** get combined-video (untrimmed, production) KO decently close so it can drive the
trim. Current: **9/14** within-10s. The 5 misses: 03.21 (+527, NO whistle in the video), 05.30-Fair
(-261) + 05.30-West (-279) (warm-up whistle picked over the real KO), 06.04 (-40) + 06.10 (-42)
(small, early). The two 05.30 games are the real targets. Swept candidate localizers on the cached
combined signals vs human GT.

**Strategies tried (all measured on the 14 GT combined games):**
- **Extended bench-dip clear** (skip a warm-up whistle when a field-empty starts up to 180s after it,
  long-clear threshold 72s): FIXES 05.30-West (its bench dip 2:50-4:14 disqualifies the 0:18 warm-up
  whistle) but BREAKS 05.10 (+258) -- 05.10's first-half dip 12:26-14:02 empties for 108s and reads
  as a pre-kickoff clear. Net 0. Bench dips and first-half stoppage dips are the same size/depth.
- **Settle-point** (KO must be after the field settles into sustained play): overshoots badly
  (05.28 +352, West-Seneca +175, 06.10 +300) -- first-half stoppages reset the "settle" point.
- **Halftime-anchored symmetric KO** (find the central halftime dip, HT=whistle before it, 2H=whistle
  after, KO = HT - (END - 2H)): **1/14** -- combined HT/2H localization is too noisy to anchor from.
- **The app's camera framing as a ball-position proxy** (both the restart detector AND raw trajectory, read
  from the app's `.mp4.jsonl` camera-framing sidecar): its center "restarts" are
  scattered mid-play passes, not the kickoff. Framing trajectory around KO: 05.30-Fair's camera center
  settles static pre-KO but the move is <180px (missed) and post-KO it parks; 05.30-West's camera center
  never goes static (warm-up shooting is continuous); 05.31-Spencerport's parks at a CORNER after KO
  (not center). This framing proxy is unusable as a kickoff signal.

**Why the 2 hard games are signal-limited:**
- 05.30-Fair: the warm-up whistle (1:45, field 0.60x busy) reads MORE like a kickoff than
  05.31-Spencerport's REAL KO (2:53, 0.56x busy) -- so no field-level threshold separates them
  (raising LO past 0.56 kills Spencerport before it fixes Fairport).
- 05.30-West: the bench dip is real but indistinguishable from a first-half stoppage (same on 05.10).
- 03.21: no whistle at all -- undoable from audio.

**Conclusion:** combined KO is at its **9/14 ceiling** for the available signals (whistle +
player-curve + camera framing as a ball-position proxy). No swept strategy beats it without an equal-and-opposite regression.
FOR TRIMMING this is workable: 9 trim-correct + 06.04/06.10 (small & EARLY -> the 4-min backup makes
them safe) = 11/14 auto-trim-safe; 03.21/05.30-Fair/05.30-West -> NTFY (and 05.30-Fair/West can't be
usefully auto-trimmed anyway -- their detected KO is a warm-up whistle ~4.5min early, so trim=KO-4min
collapses to ~0). **The real unlock is a reliable KICKOFF ball-restart** (ball placed static at the
center circle, then kicked) from the HOMEGROWN ball detector -- the app's camera framing (used as a ball-position proxy) can't provide it, but
the in-house detector (once accurate) can, and that's the definitive KO signal these games need.

---

## EXP-PHASE-15: halftime anchor — dip→whistle-before, central dip, KO decoupled (2026-07-01)

**Goal (Mark's algorithm):** the field empties at halftime, but the empty region LAGS the whistle
(players run off AFTER the whistle), so HT = the WHISTLE JUST BEFORE the halftime field-empty; if no
whistle within ~2min before the decline, fall back to the DECLINE ONSET (first players leaving).
Parameterized the HT path (`PHASE_HT_MODE` / `PHASE_HT_DIP_SELECT` / `PHASE_HT_DECLINE_REJECT_SEC`)
and swept via the authoritative `phase_detect --predict` + `phase_eval` (NOT side-probes -- the
`phase_cache` disagrees with the scorecard on `--game` runs, so all tuning went through the scorecard).

**Why the old primary failed (W.Seneca):** the committed HT anchored on a central DOUBLE-blast with a
following dip. When the real halftime whistle is a SINGLE blast (W.Seneca 30:13), it's invisible to
that rule, which grabbed a stray double-blast (32:58) sitting INSIDE the empty region -> +163s late.

**Two findings from the sweep:**
1. **central dip >> longest dip.** `longest` scored 51/63 -- a first-half stoppage can be the longest
   field-empty (06.10: a deep 90s stoppage dip at 20:52 vs the real shallow central halftime dip that
   only reaches 3-4 players near center). Selecting the most-CENTRAL dip fixes this. `central`=54/63.
2. **HT feeds KO -> must decouple.** A naive dip-first (HT drives everything) fixed W.Seneca HT but
   BROKE its KO (+0->+175s): KO's symmetric prior `ko_sym = ht - (end - sh)` shifts with HT, which
   rerouted KO's fallback from `firstw` onto a warm-up whistle (3:07). Fix: keep `ht_ko` = the
   COMMITTED halftime estimate and anchor KO (`prek` window + `ko_sym`) to it, while the OUTPUT HT
   (+ 2H window) uses the dipfirst value. KO then never moves when HT is refined.

**Result (trimmed reolink, authoritative scorecard):** committed **53/63** -> dipfirst+central+decoupled
**54/63 (86%)**: KO 13/15 (unchanged), HT **14->15/18** (W.Seneca +163->-2s, no other HT regressed),
2H 14/18, END 12/12. Fixtures byte-identical (06.08/06.06-S/05.28 unchanged). Combined-video KO
unchanged **9/14** (KO decoupled). `HT_DECLINE_REJECT` 90/120/150 made no difference (a whistle is
always found in-window on these games); kept 120. Shipped as the default `PHASE_HT_MODE=dipfirst`.

**Still-missed HT (3):** 03.21 (no-whistle video), 05.30-Fairport (+18s, borderline), 06.07-BU15
(+306s -- degenerate: the field never clearly empties so there's no halftime dip to anchor). These
need a signal the whistle+curve doesn't carry; left as-is.

---

## EXP-PHASE-14: untrimmed-KO — opt-in localize + full-field BAND anchor (resolves 13) (2026-06-30)

**Goal:** push combined-video KO past b74f0a0's whistle-clear anchor without the trust-precision
collapse EXP-PHASE-13 hit when it tried the full-field anchor. Measured on the now-**16-game**
combined cache (`phase_cache_comb\`, `_combval.py --localize`), two-front gate = trimmed stays reolink
53/63 AND combined KO improves with few confident-wrong trims.

**Two changes vs b74f0a0 (both load-bearing):**
1. **Opt-in `localize`** — `fuse_phases(signals, *, localize=False)`; the trimmed CLI + fixtures fuse
   with the default (never call `locate_game_block`), `detect_phases` (production, combined) passes
   `localize=True`. This makes the 53/63 guarantee **structural** (localization CANNOT touch trimmed),
   so `locate_game_block` is now free to be aggressive without any trimmed risk. Verified: trimmed
   reolink **53/63, END 12/12 byte-identical**; 3 fixtures pass; ruff clean.
2. **Full-field BAND anchor** — KO whistle = first blast with in-field count in
   `[0.55, 1.8] × busy` (busy = p75 of the smoothed curve) AND not-cleared. EXP-PHASE-13's full-field
   anchor used only a LOWER bound and over-localized onto the **dense both-teams-warming-up crowd**
   (06.06 warm-up ~3.0× busy read as "full" → +323s, ok=True). **The UPPER bound (1.8) is the fix:** it
   rejects that crowd (06.06-Lakefront-Sullivan warm-up 2.2-3.0× excluded, real KO 1.33× kept → -1s).

**Result (combined, 14 scoreable non-truncated reolink):** KO≤10s **9/14** (b74f0a0 baseline 8/13);
**05.31-Spencerport -83s→-1s** (warm-up whistles at 0.44× busy dropped, kickoff at 0.56× kept — this
removed a b74f0a0 DANGEROUS). Trust: **7/9 trusted-KOs correct**; the 2 wrong-trusted shrank from
b74f0a0's -83/-154s to **-40s (06.04) / -42s (06.10)** — small enough that the S3 NTFY screenshot
verify-loop catches them.

**Failed levers this session (reverted / not baked):**
- *Curve block_start = onset of longest sustained high-play run:* the steadiest high-play is MID-half,
  so block_start landed at 26:02 / 37:02 etc., overshooting KO. Scored 3-4/13. Confirms EXP-PHASE-13's
  "curve head too noisy" for onset localization.
- *Bench-dip via loosened clear (`LONG_CLEAR 120→72s`, `WINDOW 75→180s`):* fixed 05.30-Western-NY
  (bench dip 2:50-4:14 skips its 0:18 warm-up whistle → 4:55 -2s) but **broke 05.10** (+258s DANGEROUS
  — its first-half dip 12:26-14:02 empties for 108s and now reads as a lineup clear). **Bench dips and
  first-half stoppage dips are indistinguishable by duration/depth/timing at 12s sampling** — loosening
  to catch one catches the other. Kept the safe 120/75.
- *Center-ball-restart refinement of the anchor:* the sidecar's center restarts are scattered mid-play
  center passes, NOT the kickoff (06.04 has zero within 75s of its real KO). Not usable as a KO signal.
- *Symmetric-prior cross-check for trust (untrust when anchor disagrees with HT-(END-2H)):* flags the
  wrong 06.04 (anchor 7:57 vs sym 8:43) but ALSO the correct 05.31-Spencerport (its 2H is -104s, so sym
  is 104s off) — no clean separation. Not baked.

**Honest bottom line:** combined KO **9/14 (64%)** vs trimmed **53/63 (84%)** — a real +1 over b74f0a0
with smaller dangerous errors and a cleaner (structural) safety guarantee, but still short of the
trimmed bar. The 5 misses are each genuinely hard from audio + player-curve alone: no-whistle video
(03.21 — correctly untrusted), warm-up whistle over a populated field with no bench dip (05.30-Fair
— untrusted), bench dip indistinguishable from a first-half dip (05.30-West — untrusted), **missing
KO whistle** (06.04, real KO 8:37 silent → anchors the 7:57 pre-kick whistle, -40s), KO field-count
below the band (06.10, 0.50× busy, -42s). 3 of 5 are correctly UNTRUSTED (→ NTFY, no regression); 2
are trusted but only -40s and caught by human verify. This is the robust ceiling for this signal set;
a materially higher combined KO needs a signal the 180° audio+curve doesn't carry (e.g. the homegrown
ball detector's kickoff-restart once it exists, or a finer head curve that still can't separate the
two dip types here).

---

## EXP-PHASE-13: untrimmed-KO fix — locate_game_block + KO anchor (partial) (2026-06-18)

**Goal:** get KO reliable on the untrimmed combined video (the production regime) toward the trimmed
53/63 bar. Iterated against CACHED combined signals (`G:\ballresearch\phase_cache_comb\`); two-front
gate = trimmed scorecard stays reolink 53/63 (END 12/12) AND combined KO improves.
**What works (committed 415a980 -> 163c2ef -> b74f0a0):**
- `locate_game_block` wraps the validated fusion (renamed `_fuse_core`): on a combined video it anchors
  to the KICKOFF WHISTLE (first blast not followed by a sustained field-clear -- warm-up whistles
  precede the teams lining up), slices signals to the game block, fuses, offsets back. Trimmed uploads
  return `(0,dur)` = byte-identical no-op (53/63 + fixtures unaffected -- verified).
- KO = the kickoff-whistle anchor on a localized video (first blast >= block_start), not the fuse's
  within-block re-derivation (05.27 KO +54 -> -1s).
- `ko_trustworthy` = whistle/kick-anchored AND not-far-from-onset AND (ok OR localized) -- so a youth
  game with an exact KO but failed HT/2H (ok=False) is still trusted if localized; wrong-KO games stay
  untrusted (fall back to NTFY, never a confident mis-trim).
**Result (combined scorecard, 8 games cached so far):** KO<=10s **4/8** (05.10 -2, 05.07 -1, 05.27 -1,
05.28 -3); trustworthy **3/8, precision 3/3** (never trusts a wrong KO). Trimmed **53/63 unchanged**.
**Failed approach (reverted):** replacing the whistle anchor with a PLAYER-CURVE "first sustained
full-field run" onset (Mark's bench-dip idea) -- the head of the curve is too noisy, so it localized
TRIMMED videos and picked wrong onsets on combined: trimmed 53->44/63, combined KO 4->1/8. The
whistle-clear anchor is more reliable than the player-curve onset. Reverted cleanly.
**Honest state:** SAFE (no confident-wrong KO; wrong ones -> NTFY) with zero trimmed regression, but
NOT yet at the trimmed bar on accuracy. Hard remaining cases: no-whistle combined video (03.21,
`n_blasts=0`, flat curve -- likely un-doable, NTFY), recording-starts-at-kickoff (05.09 GT KO=0:00,
first whistle is a foul -- edge case even trimmed), warm-up whistle mistaken for KO where no clear
follows it (05.30 -261s, the whistle-clear heuristic's weak spot). Full 18-game combined scorecard
pending the signal cache (`_cacheall` on the box, ~10 games left).

**More attempts (Mark's hints: "one clear anchor per game, work forward/back" + "combine factors:
whistle + players + static ball + timing") -- net-negative, reverted to b74f0a0:**
- *Opt-in `localize` flag* (fuse_phases localize=False default; detect_phases -> True): CLEAN idea --
  makes the trimmed 53/63 guarantee STRUCTURAL (localization never runs on trimmed) instead of relying
  on a no-op. Worth keeping if this line is resumed.
- *Combination anchor: KO whistle = first whistle over a FULL field* (both teams on; warm-up whistles
  are over a sparse field). Verified the discriminator on the signals: 05.30 kickoff 6:04 @ 11 players
  vs warm-up 1:45/2:03/2:55 @ 4-6; 05.27 9:25 @ 7 + ball-restart vs warm-up 4:50 @ 2. It **fixed 05.30
  combined KO -261 -> -2s** (real win) and lifted combined KO 4/8 -> 6/13. BUT it **OVER-localizes**:
  it localized ~7/13 games, ~5 to a WRONG block, and those pass the sanity gate self-consistently
  (06.06 +323, 05.31 +72, both ok=True), so trust precision collapsed (whistle-clear: 3/3 -> full-
  field: 2/7). No trust rule (require ok / require localized / not-far) recovered precision because the
  wrong localizations look valid. The accuracy gain is not worth the safety loss.
**Conclusion:** the whistle-clear localization (b74f0a0) is the precise sweet spot -- conservative
(localizes few games, but correctly -> precise trust), which is what a safe auto-trim needs. Reliably
LOCALIZING the game block on an untrimmed combined video is the hard open problem; player-count-based
anchors (onset, full-field) improve accuracy but over-localize. **Honest bottom line: combined KO is
accurate for ~half the whistle-capable games and SAFE (wrong KO -> NTFY) with zero trimmed regression,
but NOT at the trimmed 53/63 bar.** Next idea if resumed: a per-game CONFIDENCE score for the block
localization (only trust high-confidence blocks) rather than a binary localized flag; or anchor on the
HALFTIME multi-whistle (loud, mid-game) where present and derive KO from the equal-halves structure.

---

## EXP-PHASE-12: untrimmed (combined-video) KO fails — diagnosis (2026-06-18)

**Why:** productionizing phase detection to (maybe) replace the NTFY game-start question needs the
detector to run on the **untrimmed combined video** (warm-up -> game -> post-game), not the trimmed
game-only upload it was tuned on. Validation via `detect_phases` on combined videos (real polygon)
vs human GT: 05.10 KO -2s / 05.07 -1s (clean), but 03.21 **KO +527s with ok=True**, 05.09/05.27/05.28
hundreds of s off. So it does NOT reliably find the game start untrimmed.
**Method:** cached combined-video signals (`G:\ballresearch\phase_cache_comb\<gid>.json`) + dumped
`fuse_phases(debug=True)` internals for 03.21 (confident-wrong late), 05.27 (early, ok=False), 05.10
(clean) — so fix iteration is now instant.
**Three mechanisms:**
1. **No-whistle combined video (03.21):** `n_blasts=0` (the combined.mp4 audio lacks the whistle even
   though the trimmed upload has it) + very low counts (`med_play=4`, so the 0.6x full-field gate is
   meaningless). KO falls to the symmetric prior; HT is also misplaced; the result is internally
   symmetric (h1≈h2≈31.6) so the **sanity gate passes (ok=True)** -> a confidently-wrong shifted fit.
   This is the dangerous case (would trim 9 min into the game).
2. **Warm-up / mid-half artifacts (05.27):** first whistle 4:50 is warm-up, first multi 25:37 is a
   first-half foul; the "first whistle / first multi" heuristics grab them instead of the real HT
   (49:28), shifting everything early. Sanity gate caught it (ok=False -> NTFY). Safe but wrong.
3. **Clean structure works (05.10):** one unambiguous HT dip (field empty 51:00-57:00) + KO whistle
   10:04 -> all four within 3s. Proof the fusion logic is fine WHEN the game block is located.
**Root cause:** the fusion assumes the game fills the video (true trimmed, false untrimmed) via
"first X" heuristics; it never LOCATES the game block. The robust anchor is the **one halftime dip
with sustained play on BOTH sides** (warm-up has no such dip; post-game empties but never refills).
**Fix plan (next):** (a) locate the game block = longest sustained-activity region bracketing the one
central full-both-sides HT dip; run the (validated) fusion anchored to that block, ignoring warm-up
/post-game tails. (b) anchor KO/HT to whistles/multis WITHIN the block, not the first in the video.
(c) SAFETY: a KO not whistle/kick-anchored (symmetric-only) or a no-whistle combined video is NOT
trustworthy for trimming -> force NTFY fallback; and reject a KO far from the block's activity onset
(kills 03.21's ok=True). (d) **Two-front validation per change: must not regress trimmed 53/63** while
improving combined-video KO. Approach cleanly as a `locate_game_block` pre-step so the validated
`fuse_phases` core stays intact.

---

## EXP-PHASE-11: wind whistle FPs — no global gate possible; trailing-gust END guard (2026-06-30)

**Goal (Mark): handle wind globally, not END-only — "wind is usually all game."** Correct: the global
loudness gate (below) fixed not just 06.06-S END but also West Seneca HT (+163->-2) and 05.30 HT
(+18->0), both wind FPs at other boundaries. Wind FPs are an all-game phenomenon.
**Infrastructure:** `whistle_blasts` now also returns a per-blast peak-loudness ratio (max frame
loudness / p75); cached as `blast_loud` and populated for all GT games via a new `--recompute-whistle`
(re-runs only the audio whistle pass, keeps the slow cached player-curve + ball signals).
**Global gate -- FAILED.** Swept a global "drop blasts < Nx p75" gate: at 12x, reolink within-10s
**52 -> 44** -- it fixed 3 (06.06 END, West Seneca HT, 05.30 HT) but BROKE 7 (05.07 HT +449, 05.27
KO-275/END-747, 05.31, 06.01, 06.07, 06.10) by dropping their quieter REAL whistles. Tested
pitch-stability (loudness-independent) as the alternative axis -- ALSO fails: in poor-audio games the
real whistle is itself faint AND pitch-smeared (05.07 HT 6.8x / 394Hz spread; West Seneca END 5.5x /
289Hz; vs 06.06 clean whistles 17-25x / 11-31Hz). A wind-masked / distant-ref whistle is
indistinguishable from a wind gust by loudness OR pitch -- the separating information is not in the
audio, so ANY global gate necessarily over-prunes those games.
**Fix that works -- trailing-gust END guard.** Wind resonating at the ref pitch fires a FAINT "multi"
in the minute AFTER the real full-time whistle (06.06-S: real 80:14 ~30x, gust multis 80:51/81:03
~8-11x; the "last late multi" rule grabbed 81:03 -> +48s). Override the last late multi ONLY when it
is faint (< LOUD_GATE x p75) AND a loud multi sits within 120s before it -- that loud multi is
full-time, the faint trailer is wind. A loud multi is NOT preferred over a quiet final whistle in
general (that regressed an END to +746s by picking a loud mid-half foul), so quiet-final-whistle games
are untouched.
**Result (reolink, vs human GT):** 06.06-S END +48 -> **-1s**; reolink END **11 -> 12/12** (every
scoreable END within 3.1s), within-10s **52 -> 53/63 (84%)**, median 1.1s, KO/HT/2H unchanged, zero
regressions. LOUD_GATE default 12x (env `PHASE_LOUD_GATE`).
**Open:** HT wind FPs (West Seneca +163, 05.30 +18) are a different mechanism (not "trailing" a louder
whistle) and a loudness gate there would drop 05.07's faint 6.8x real HT -- deferred; needs a
non-loudness signal (e.g. corroborate HT against the player dip, which it already partly does).

---

## EXP-PHASE-10: remaining two full-file misses are within-tolerance edge cases (2026-06-30)

After EXP-PHASE-07/08/09 the only full-file (non-truncated) reolink misses left are both small and
both within Mark's 3-min bound; chased both, neither warrants a risky change now.

**06.06-S END +48s (whistle false positives).** GT END 80:15 is a real, loud, pitch-stable whistle
(verified by re-decoding the audio: f0 locked at 3575-3618 Hz, loudness up to ~30-37x the 75th-pct,
tonality 0.78-0.84). Mark confirmed by ear there is NO whistle at the two later detected "multis"
(80:46, 81:03). Re-decode shows those are rising/falling-pitch CROWD/VOICE sounds (80:46 glides
2842->3230 Hz, 80:55 sweeps up then down) at only ~4-12x p75 -- the STFT's +/-300 Hz pitch band
catches part of the glide, so `whistle_blasts` fires a false multi, and the END "last late multi"
rule latches onto post-game crowd noise. **Clean discriminators: pitch STABILITY (a ref whistle
holds one pitch; a cheer glides) and LOUDNESS (real is ~3-8x louder).** Not fixed: it needs a
pitch-stability/loudness filter inside `whistle_blasts`, which changes global blast detection and
requires re-decoding every game's audio + re-verifying the 52/63 -- real regression risk for a miss
already inside tolerance. Logged as the next whistle-precision improvement.

*Tried (Mark's suggestion): wind-noise reduction as a pre-filter (PR #77 `experiment/wind-noise-
reduction`).* Re-decoded 06.06-S at 16 kHz and ran the whistle STFT on the original vs `afftdn=nf=-25`,
`hp120+afftdn`, `afftdn=nr=25:nf=-30:tn=1` (tracked), and `hp120+afftdn_tracked`. **Negative result:**
every afftdn variant keeps the real 80:15 whistle BUT leaves the 80:51/80:55/81:03 gust FPs intact
(identical end-window blasts), and the tracked variant ADDS blasts (23->31 multis). afftdn removes a
broadband noise FLOOR; these FPs are a TONAL transient (a gust resonating through the mic at ~3.4 kHz),
which spectral denoise is designed to preserve -- consistent with WIND_NOISE.md (afftdn shaves only
~0.7-4.6 dB off the gust; the `noisereduce` hybrid, not on the box, is "modest" too). Conclusion: wind
denoise is the wrong tool for tonal-gust whistle FPs; the discriminator must be pitch-stability +
loudness inside `whistle_blasts`, not audio pre-cleaning.

*Follow-up experiment (06.06-S only, per Mark): a per-blast LOUDNESS gate.* Measured per detected
blast its peak loudness (xp75 frame loudness) and pitch spread. The real END whistle (80:14/80:15)
is 16-21x p75; the three gust FPs (80:51/80:55/81:03) are only 5.5-9.7x. A peak-loudness gate of
**>=10-14x p75** (comfortable margin) kills all three FPs and resolves END to 80:14 (= GT 80:15, +48s
-> ~+1s) while KEEPING every real boundary (KO 17.6/14.3x, HT 20.9/24.8x, 2H 17.4x). Loudness alone
sufficed -- pitch-stability not even needed. A referee whistle is genuinely loud + pitch-locked; the
gust whistle-through-the-mic is quieter + sweeps. **Caveat before rollout:** a global loudness gate
could drop a quieter wind-masked real whistle in another game, so a full rollout needs --recompute on
all games + full scorecard re-verify (at native 44.1kHz, re-calibrating the multiple). On 06.06-S the
fix is clean and unambiguous.

**06.10 KO +24s (upload trimmed exactly to the kickoff).** Mark confirmed the YouTube/trimmed upload
starts right at the kick (field full of players from frame 0; GT KO = 0:00 trimmed). There is no
pre-kick signature (no static-center-ball restart, no kickoff whistle in-frame) so the detector
latches onto the first in-play foul whistle at 0:24. A guard (`ko_sym<=15` + field-full-at-frame-0
-> KO=0:00) both missed 06.10 (its ko_sym is ~18s) and regressed another game's KO (13->12/15), so
it was reverted. Left as a within-tolerance limitation; not truncation (the kickoff IS captured, at
frame 0) so it is not flagged.

**State:** reolink within-10s **52/63 (83%)**, median **1.1s**; KO 13/15, HT 14/18, 2H 14/18, END
11/12. All large full-file misses fixed (EXP-PHASE-07/08/09). The remaining HT/2H reolink misses are
all in truncated games (06.07 BU15/Lakefront, West Seneca, 03.21) or dahua (no whistle).

---

## EXP-PHASE-09: 2H anchors to the FULL-field refill whistle (closes 05.28) (2026-06-30)

**Hypothesis (verified on cached signals):** 05.28 2H -92s. The 2H whistle picker took the first
whistle after the HT dip offset on2, which is a stray warm-up whistle blown while players are still
trickling back (48:06, only 5 in-field). The REAL 2H whistle is a detected blast at 49:38 (= human
GT) where the field is FULL (11 in-field = med_play); the ball model missed the 2H restart, and the
only nearby restart is a no-whistle one 86s later (51:04, a mid-half re-acquire).
**Method:** (1) `w2_full` = first whistle after on2 where the field is full (`pcount_at >= 0.6x
med_play`); use it as the refill whistle, falling back to the first whistle after on2 when none is
full. (2) when the refill whistle is full-field-corroborated, narrow the "trust a later no-whistle
ball restart over the whistle" window from 90s to **60s** -- the kickoff ball moves within ~a minute,
so a restart 86s later (05.28 51:04) is mid-half (keep the whistle), but a restart ~25s after a
pre-kickoff whistle (06.10 50:48 after 50:23) is still the kickoff (keep the restart). Isolated to
the 2H whistle/override; KO/HT/END untouched.
**Result (reolink, vs human GT):** 05.28 2H -92->**+0s**, 06.10 2H held at **-3s** (the gap-based
60s window distinguishes 06.10's 25s restart from 05.28's 86s). Reolink within-10s 51->**52/63
(81->83%)**: 2H 13->14/18, KO/HT/END unchanged, median 1.1s. No regressions.
**Conclusion:** the 2H kickoff whistle is the first whistle once BOTH teams are back in formation,
not the first whistle while players trickle on; and "is the nearby no-whistle restart the kickoff?"
is a function of its gap to that whistle (~within a minute). Remaining full-file reolink misses:
06.06-S END +48, 06.10 KO +24, and one large KO outlier (max 335s, a truncated game).

---

## EXP-PHASE-08: 2H prefers the whistled kickoff over a preceding warm-up restart (2026-06-30)

**Hypothesis (walking 05.27 with the worklist):** 05.27 2H missed by -60s -- the detector picked a
no-whistle full restart at 54:04, but the real 2H kickoff (human GT) is 60s later at 55:04, a
full+center restart with a tightly-coupled whistle (ball 55:03, whistle 55:04). The 2H picker took
the FIRST kickoff()-passing restart in the break window, so the warm-up restart beat the whistled
kickoff right after it. The KO path already handles this (nxt_ko: a no-whistle restart immediately
followed by a whistled kickoff -> trust the whistled one); the 2H path lacked it.
**Method:** before the 2H decision, if the first break-window kickoff is no-whistle, look <=75s ahead
for a whistled full kickoff and prefer it. Isolated to the 2H selection; KO/HT/END untouched.
**Result (reolink, vs human GT):** 05.27 2H -60->**+0s**. Reolink within-10s 50->**51/63 (79->81%)**:
2H 12->13/18, KO/HT/END unchanged, median 1.3->1.1s. No regressions.
**Conclusion:** the warm-up-restart-then-whistled-kickoff pattern needed the same nxt_ko treatment in
the 2H path as in KO. Does NOT help 05.28 (real 2H 49:38 has NO detected ball restart and a stray
whistle 92s before it -- the EXP-PHASE-01 ball-in-play gap, still open).

---

## EXP-PHASE-07: 06.08 KO/END — under-counted opening kickoff + collapsed final whistle (2026-06-30)

**Hypothesis (from walking 06.08 with Mark):** 06.08 (full, non-truncated) missed both KO (+163s)
and END (+315s) while HT/2H were already +0. Mark confirmed from YouTube: the real kickoff is a
center static-ball restart (1:57) + whistle (1:59), and the final whistle at 93:57 is a clear
multi ("twit..twit.....tweeeeeeeeet") with players staying on the field afterward.
**Root cause (verified on cached signals, instant re-fuse):** (1) **KO** — the 1:59 kickoff was a
CENTER restart with a tightly-coupled whistle (1.8s) but only **5** in-field detections, under the
0.6x-median full-field gate, so it was dropped from `prek` and KO jumped to a 4:42 warm-up restart.
(2) **END** — the final multi-blow collapsed into a **single** cached blast (5639.0s = 93:59; the
whole game had only one detected "multi", at 66:22, where two blasts happened to land 0.4s apart),
and because players stay on the field after full-time the player-curve last-play `off2` sat at
end-of-file (99:12). END only anchored to multis -> fell through to `off2` = +315s.
**Method:** (1) include in `prek` a center restart with a whistle <=3s AND a MODERATE field
(>=0.4x median crowd) — accepts the under-counted real kickoff but still rejects an early warm-up
whistle over a near-empty field (05.31 Spencerport: a coincidental tight whistle at 0:30 over just
2 players is NOT the kickoff; real KO is the full restart at 1:45). (2) END: when no late multi
registers, anchor to the LAST whistle blast in the valid 2H window (refs don't whistle after
full-time, so the last blast IS the collapsed final whistle). Both changes isolated to the KO/END
branches; HT/2H/sanity-gate untouched.
**Result (reolink, vs human GT):** 06.08 KO +163->**-1s**, END +315->**+1s** (HT/2H stayed +0; all
four now within 1s). 05.31 Spencerport KO restored (warm-up regression caught + gated: 0:30 ->
**2:53-8s**). Reolink within-10s **48->50/63 (76->79%)**: KO 12->13/15, END 10->11/12, HT/2H
unchanged, median 1.3s. Zero protected-boundary regressions.
**Conclusion:** the full-field gate must flex for the opening kickoff (corroborated by a tight
whistle), and END must fall back from "multi" to "last whistle of the game" when the final
multi-blow merges into one blast. Remaining full-file reolink misses: 06.10 KO +24, the youth
warm-up-on-field 2H gap (05.28, EXP-PHASE-01), and one large KO outlier (max 335s).

---

## EXP-PHASE-06: anchor HT to the dip-preceding whistle + whistle-only 2H kickoff (2026-06-30)

**Hypothesis (Mark):** the HT-selection family (05.27/05.28) and 06.01 2H miss even though the
spot-on whistle is already a detected blast — HT leans on the player-dip (which lags the whistle by
~2min as youth players walk off slowly) and 2H requires a center ball-restart (sometimes missed by
the ball model). Both ignore the whistle. Halftime is usually a multi-blow but its spread varies
(~10s spread, or a tight tweet-tweet that the <0.4s merge collapses to one), so the 5s multi
clustering registers neither.
**Method (fusion-only, cached signals -> instant re-fuse, no re-decode):** (1) recompute wide
multis from the cached `blasts` with an 11s gap (kept the 5s `multis` for htc/END). (2) when no
central 5s-multi-with-following-dip registers, anchor HT to the whistle PRECEDING the halftime dip:
take the dip-cluster onset (merge runs split by a brief mid-break refill, <=60s gap), look back 180s
(not the old 60s snap to the lagging dip) for a wide multi, else the nearest single blast. (3) 2H =
the first whistle once the field has refilled (HT dip offset `on2`); a no-whistle ball restart in the
break window only outranks it if it is <=90s after that whistle (else it is a mid-half re-acquire,
not the kickoff). Validated on the box (`--predict --gt-only` + `phase_eval --human-only`).
**Result (reolink, vs human GT):** 05.27 HT +139->**-1s**, 05.28 HT +194->**-2s**, 06.01 2H
+379->**0s** (bonus 06.08 2H -191->**0s**). Non-truncated reolink HT within-10s **9/11 -> 11/11**;
reolink within-10s 44/63 -> **48/63 (70->76%)**, median 1.6->1.3s (HT 12->14, 2H 10->12, END max
1655->314s). No protected (non-truncated reolink) boundary regressed; KO/END/sanity-gate untouched.
**Conclusion:** anchoring HT to the dip-preceding whistle and accepting a whistle-only 2H kickoff
fixes the HT-selection family + 06.01 without disturbing the KO-signature work. Cost: heat 05.28 2H
+85->-92s (non-protected; both wrong either way — a youth warm-up-on-field game with a stray whistle
after the short dip, real 2H 3min later). Remaining: 05.28 2H and the youth warm-up-on-field 2H/END
gap (EXP-PHASE-01) still need ball-in-play, and dahua KO/2H still lack a whistle.

---

## EXP-PHASE-05: signature-driven kickoff (KO/2H) + interactive GT review (2026-06-30)

**Hypothesis (Mark):** apply the kickoff signature throughout the video — whistle + static ball at
centre + (most) players on the field, then motion — to fix KO/2H, which were grabbing wrong restarts.
**Method:** interactive review (Mark verified each off-boundary on YouTube against the trimmed-raw
upload = the YouTube video, so YT time = trimmed-file time directly). Corrected GT where wrong, then
two detector passes (commits 40e7720, c6c378a): KO/2H = a CENTER ball-restart corroborated by a
kickoff whistle (tight to the ball ≤3s, OR part of the 2H "ready" multi-blast, OR no-whistle for
wind-masked games) AND a near-full field (relative threshold ~0.6×median in-play count, since YOLO
under-counts at distance so absolute counts can't separate one-team from both-team restarts). KO =
first pre-HT kick, 2H = first kick in the break window. Eval scores truncated games per-boundary.
**Result (reolink within-10s):** KO 6→**12/15**, 2H 5→**10/18**, HT 12/18, END 10/12, median **1.6s**.
Exact fixes: West Seneca KO +384→0, 05.27 KO +114→0, 05.30 2H -80→-1, 05.31 2H -50→-1, 06.06-S KO
-31→0, 05.28 KO -13→-1. GT errors caught: 06.06 KO (truncated), 06.10 HT (42:23→44:25, detector was
right), West Seneca END (truncated).
**Conclusion:** the kickoff signature works; the discriminating feature is a whistle TIGHT to the
ball (positioning whistles fire ~50-80s early), not the player count (too noisy at distance). Cost:
the 2H discriminator regressed 06.01 2H (+379) and the long/odd 06.08 (rejected) — to clean up next,
along with the HT-selection family (05.27/05.28/West Seneca grab the wrong halftime multi).

---

## EXP-PHASE-04: full-coverage phase eval — score ALL GT games, not reolink-only (2026-06-30)

**Hypothesis:** the prior "48% within-10s" was measured on ~13 reolink-heavy games (the detector was
reolink-only). The honest number across the full human-GT set (38 scoreable games, 25 dahua + 13 reolink)
will be lower, and will localize where the detector actually fails.
**Method:** dropped the reolink-only filter; made the dahua paths fire — `find_fullframe_video` (dahua
`combined_video` is often missing/odd), AUTO-detected frame + ball orientation (vote in-field persons/
detections both ways; `video_rotation` is inconsistent across the 2024 archive — raw files tagged rot=0),
`thread_type=AUTO` decode, no-audio crash guard, and `segment()` placeholder + central-multi HT for youth
games whose field never empties. Recomputed the per-game signal cache for all 25 dahua games on the box
(CPU, ~10 min/game; 4-core box, single worker — 2 parallel workers oversubscribe and are slower). Added a
video<->GT misalignment guard: exclude games where |voff+vdur - gt_dur| > 120 s (incomplete or multi-game
videos can't map to GT). Vision-verified orientation + that predictions land on real events.
**Result (vs human GT, 33 aligned games; 5 dahua excluded as data issues):**
- combined within-10s **33%** (43/132), median 49 s.
- **reolink 60%** (31/52), median **3 s** — UP from the old reolink "48%" (no-play robustness +
  symmetric HT/2H pair selection fixed 05.07/05.30/06.06). Near-perfect: Upper_90, 06.04, 05.07, 05.30.
- **dahua 15%** (12/80), median 128 s — HT/END decent (player-curve dip + order: 06.15 HT -1 s, 09.21
  HT -9 s, 07.02 2H -11 s), KO/2H poor (no usable whistle at 8-16 kHz; KO/2H lean on ball
  restarts — read from the app's camera framing as a ball-position proxy or, for some games, from
  reference-model detections — whose center-circle cluster is often mis-detected = a goal-area restart).
- 5 misaligned-video games excluded (flash 06.01 -20 min incomplete `-raw`, 10.04, 10.13 +76 min
  multi-game `combined.mp4`, heat 05.19, 05.28).
**Conclusion:** coverage solved; reolink phase detection is genuinely good (60%, median 3 s) and the
whistle is the load-bearing signal. Dahua is the open problem: with no whistle, KO/2H need a better
center-restart selection or a player-curve 2H (field-refill after the HT dip) rather than the noisy
ball-restart signal. The honest full-set number is 33%, not 48% — the 48% was a reolink-subset artifact.

## EXP-PHASE-03: multi-signal phase detector (player-curve + whistle), half-length AGNOSTIC (2026-06-28)

**Hypothesis (Mark):** the fixed-40-min assumption (EXP-PHASE-02) doesn't generalize — younger ages play 30-min
halves, tournaments are shorter, flash halves vary. Instead combine signals that don't assume a half length:
the WHISTLE (multi-blast = halftime/end) AND a PLAYER detector inside the field mask (the ~20 field players are
OFF the field during the halftime break). Add ball-at-center for kickoffs.
**Method (`G:\ballresearch\phase_detect.py`):** backbone = **player-on-field count curve**. Sample ~1 frame / 10s,
run `yolo26n.onnx` (COCO, person class, 1280px) and count persons whose foot-point is inside the field polygon.
Curve goes low -> high(1H) -> **low(halftime, field empties)** -> high(2H) -> low, with NO half-length assumption.
Segment: halftime = the longest SUSTAINED low-player run in the middle 20-80% of the game; 1H = first-play->halftime,
2H = halftime->last-play. **Whistle refinement** (when 44.1kHz trimmed audio exists): HT = multi-blast at the dip,
2H = first whistle once the field refills, END = largest late multi-blast with KO>=0 (the KO>=0 cap excludes
post-game whistles), KO = HT-(END-2H) [measured half] snapped to a kickoff whistle if one is right there. Curve +
whistle cached per game (`phase_cache/<gid>.json`) so the expensive pass runs once; idempotent. Sanity gate rejects
implausible fits (KO<0, break not 2.5-18min, half not 15-50min, |h1-h2|>3min) — never writes garbage. Writes
game_state source=`phase_video_whistle` + `_phase_meta`.
**Gotchas found + fixed:** (1) trimmed uploads are **1920x1080 anamorphically squeezed** from the 7680x2160 source
-> scale the field polygon by (0.25, 0.5), NOT uniform. (2) full-frame yolo@1280 over a 7680-wide panorama misses
small field players (catches only big sideline people); the 1920-wide trimmed file needs no tiling. (3) symmetry-only
half selection is fragile (EXP-PHASE-02's lesson); the player halftime-dip removes the half-length guess entirely.
(4) post-game whistles fooled END until the KO>=0 cap. (5) detached `python > log` is block-buffered -> use `-u`.
**Result — 6/04 Irondequoit (frame GT KO=2:37 HT=42:37 2H=50:16 END=90:09):** KO 2:41 (+4s), HT 42:34 (-3s),
2H 50:16 (0s), END 90:09 (0s); h1=h2=39.9. **All four within ~4s — never assuming 40min.** Batch over all 24
reolink: **2 new clean auto-phased games** beyond EXP-PHASE-02's 6 — heat 5/28 Fairport (40-min: KO 4:09/HT 44:17/
2H 48:06/END 88:13) and heat 6/06 Lakefront_Sullivan (**36-min** halves: KO 4:25/HT 41:05/2H 44:51/END 81:03) —
both vision-verified (kickoff = teams in formation, mid-halftime = empty field). The 36-min game proves the
half-agnostic claim. Sanity gate correctly REJECTED 3 fits whose "halftime" was a 1.3-1.8min stoppage (5/30 Fairport,
5/31 West_Seneca_14.40, 6/07 Lakefront_home) and flagged 6/08 Hilton_Flaitz (American-football-marked field, sparse
kickoff, 45-min/99-min — same game removed in EXP-PHASE-02). 3 games had no detectable halftime dip
(no-play-plateau: 5/30 Western_NY_Flash, 6/06 Fairport, 6/07 BU15).
**File-location fix (2026-06-28):** the detector first globbed `D:\soccer-cam-storage` and reported 6 "missing file"
games — WRONG. The canonical source is the **F: archive folder** (`F:\Heat_2012s\<date>...`, `F:\Flash_2013s\...`,
where game.json lives): named-subdir trimmed upload + `-raw` sibling + combined.mp4 + match_info.ini. Fixed
`files_offsets` to read the F: archive folder. After the fix: flash 3/21 processes (indoor-dome game, no whistle ->
player-curve-only, asymmetric -> rejected, manual). The rest were NOT real missing files: heat 5/07-16:12, flash
5/10-11:19, 5/30 Spencerport-19:43, 5/31 WSeneca-12:40 are **aborted false-starts** (combined.mp4 is 32-87s; each has
a real-game sibling or no game); heat 7/22 is a 2025 raw-segments-only recording (no trimmed/combined). So no real
2026 game is missing its file on F:.
**Conclusion:** the multi-signal detector clears the 10s bar without any half-length assumption, generalizes to
shorter-half games, and works on 16kHz games via the player curve alone (whistle-cut audio no longer fatal). It is
the general phase detector; EXP-PHASE-02's whistle+40min stays valid for the 6 heat-40 games already anchored.
**Failure mode found — HALFTIME WARM-UP ON FIELD (2026-06-28):** cross-checked the detector (--force, no write)
against the 3 manually-set `play_windows` games. The manuals confirm Mark's variable-half point: flash 5/09 ~34min,
flash 5/10 ~38min, heat 5/31 Spencerport ~30min halves (a fixed-40 detector misses all 3). The detector gets HT
(halftime START) RIGHT on all 3 (flash 5/10 42:09 vs PW 42.2min; Spencerport 31:50 vs 31.9min) but UNDER-estimates
2H and END because these teams **warm up on the field during halftime** -> the player-count dip is short (just the
initial clear-off), the "field refills" signal fires on the warm-up, so the 2nd half comes out too short. The sanity
gate REJECTED 2 of 3 (break <2.5min) but flash 5/10 slipped through as a symmetric-but-wrong "OK" (32min half vs real
38; END 12min early). **Lesson: the numeric gate is necessary but NOT sufficient — vision-verification (kickoff
formation + empty-halftime frame) is the real gate; only write what's been eyeballed.** The 2 written games (5/28,
6/06 Sullivan) were vision-verified; the 3 play_windows manuals are kept (better than the warm-up-shortened auto fit).
**Fix (needs ball signal):** distinguish halftime warm-up from real 2nd-half play via ball-in-play (ball moving /
ball-at-center kickoff), which separates scattered warm-up from coordinated play — pending the marathon's ball
detections reaching 2026 games. Until then, warm-up-on-field games stay manual.
**Next:** combined.mp4 fallback for the no-trimmed-file games (player curve works on 16kHz video; warmup at file
start needs handling); ball-at-center kickoff to fix the warm-up 2H/END + rescue the no-dip / rejected games
(post-marathon-on-2026); locate recordings for the 2 no-rec-dir games. Player counts could also be cached as a
per-game signal for the active-play training filter.

---

## EXP-PHASE-02: whistle template + 40-min-structure phase detector — <1s on all boundaries (2026-06-28)

**Hypothesis (Mark):** the referee whistle marks halftime/end; combined with the fixed half length (40 min for
Guzzetta/heat 2026) the whole phase structure can be pinned to ~seconds — far better than the detection-density model
(EXP-PHASE-01, ~4 min) or generic FFT-band whistle detection (EXP-012, ~2 min, "too noisy").
**Method (`G:\ballresearch\whistle_phases2.py`):** (1) STFT the game audio; per frame find the dominant 2-5.5kHz peak +
its tonality (band-energy / 1-8kHz). (2) The generic FFT band fails (crowd/wind), and matching the *exact* kickoff
spectrum fails (pea-whistle warble) — so detect by **pitch**: the ref uses ONE whistle pitch all game. (3) **Self-
calibrate the pitch via the 40-min lock:** try each candidate pitch; keep the one whose whistles form a 'halftime' with a
whistle ~40min BEFORE (kickoff) and a 2nd-half kickoff 4-13min after whose +40min lands on a whistle (end). Derive
kickoff = HT-40, end = 2H+40, snap to whistles.
**Result — 6/04 Irondequoit (Guzzetta), vs Mark's frame-precise GT:** winning pitch ~4250Hz (fit 3/3, 34 whistles).
kickoff 2:37.8 (GT 2:37), halftime 42:37.8 (GT 42:37, 1st half=40.00m), 2nd kickoff 50:16.2 (GT 50:16), end 90:09.2
(GT 1:30:09). **All four boundaries within ~1 second.** The kickoff whistle alone is weak (lower tonality under kickoff
crowd noise), but it's recovered by the HT-40 derivation + corroboration, so no separate kickoff detector is needed when
the structure locks.
**Conclusion:** whistle-pitch + 40-min self-calibrating structure-fit clears the 10s bar (~1s here). This is THE phase
detector for the 40-min-half games. Generalize/batch across Guzzetta 2026; for games where the kickoff/2H whistle is
missing, sharpen the derived restart with the ball-at-center cue in the tight post-derivation window (Mark's hint).
Supersedes EXP-PHASE-01 (density model) and the play_windows seeds for these games.
**Audio-rate scoping (important):** the whistle (~4350Hz) needs Nyquist > 4.4kHz. **2024-25 Dahua games have 8000Hz
audio (Nyquist 4kHz) -> the whistle band is CUT OFF**, so the whistle detector CANNOT work on them (this is exactly why
EXP-012 found whistles unreliable — it was run on 8kHz Dahua). **2026 Reolink: trimmed/upload audio 44.1kHz, combined.mp4
16kHz (Nyquist 8kHz) — whistle intact.** So: whistle+40min detector applies to **2026+ Reolink games**; the 2024-25
Dahua games keep their human game_state (they have it) or need the density/ball method.
**Batch input correction (2026-06-28):** combined.mp4 (16kHz) is UNRELIABLE for the batch — it cuts the whistle's upper
harmonics and (with pre/post-game crowd/PA audio) lets spurious low tones win the pitch search (6/04 picked a bogus
2050Hz with a negative kickoff). Inconsistent (6/15 happened to match its play_windows GT; others failed). **Use the
TRIMMED upload file (44.1kHz, game-only)** — reproduces 6/04 exactly (4250Hz; 2:37/42:37/50:16/90:09, all ~1s). Map
trimmed-time -> (seg,f) via `match_info.ini start_time_offset` (varies per game: 6/04=6:00, 6/15=1:00). Batch tool:
`G:\ballresearch\whistle_batch2.py` (writes game_state source=whistle_40min + `_whistle_meta`{trimmed_times,offset,pitch,
score} for traceability; writes only clean 40-min fits, logs the rest).
**Batch outcome (heat-2026, 19 games):** **7 written** with whistle-anchored game_state — 6/04 (4250, GT-validated),
5/07_18.28 (3750), 5/27 (3750), 6/01 (3850), 6/08 (3450), 6/10 (3950), 6/15 (3550, via raw-file fallback). Two refinements
proved out: (1) **pitch constraint to 3-4.8kHz** — 6/08 had a spurious 2250Hz lock; constrained, it found the real 3450Hz
whistle; 5/28's 2050Hz had no in-range whistle -> honest no-fit. (2) **raw.mp4 fallback** (44.1k/16k full recording,
offset 0) rescued 6/15 (its trimmed upload was a corrupt 52MB stub). **9 no-fit + 3 no-trimmed-file** — no-fits failed at
BOTH trimmed(44.1k) and raw(16k) in 3-4.8kHz, so it's poor ref-mic audio or non-40-min sub-games, NOT a pitch issue.
Those need the marathon's detections (ball-at-center kickoff fallback, once it reaches 2026 games) or manual phase-editor
entry. Net: whistle detector delivers sub-second phases for the games with a clean ref-whistle; ~37% of heat-2026 here.
**Auto-half-length is UNRELIABLE (don't pursue):** tried sweeping the half length (25-45min) for non-40-min leagues
(flash ~34-38min). On 6/04 it picked **half=27min** (perfectly symmetric spurious whistle pair, sym=0) over the correct
40min (sym=6s) — symmetry-only scoring rewards any coincidental symmetric pair. The half length must be a KNOWN league
constant (heat/Guzzetta 2026 = 40min, confirmed). flash halves vary per game (34-38) so even a fixed flash-half won't fit
cleanly -> flash-2026 phases need ball-at-center kickoff (post-marathon) or manual phase-editor. Whistle+fixed-40 is the
solution for the heat/Guzzetta 2026 games only.
**Vision-verification pass (2026-06-28):** decoded the frame at each detected kickoff for the 6 non-GT anchored games.
**5 confirmed game-in-progress** at kickoff (5/07_18.28, 5/27, 6/01, 6/10, 6/15) + 6/04 (frame-precise GT) = **6 verified
whistle-anchored games**. **6/08 REMOVED** — its detected kickoff (0:19, score-2, 21-min offset) was an empty
football-marked field; reverted to needs-manual. Lesson: low fit score + odd offset = "don't trust"; require score 3 +
non-empty kickoff frame.

---

## EXP-PHASE-01: train a game-phase detector on human phases (detection features) — ~4m MAE, marginal (2026-06-27)

**Hypothesis:** Mark's 27 human `game_state` sets (now in `game.json`, aligned (seg,f) space) can supervise a phase
detector (no upload offset / fps drift, unlike play_windows). Features were derived from a reference model's
outputs; the targets were the human phase annotations.
**Method:** a small phase model over those features, evaluated leave-one-game-out on the 19 games with human
phases. (Whistle dropped — corrupt-audio decode + EXP-012 already showed
it's noisy.)
**Result (LOO MAE, minutes):** kickoff 5.2 · HT-start 4.8 · 2H-start 5.2 · **game-end 2.3** · overall **4.4** (4.1 with
per-boundary calibration). game-end within-2m 12/19; kickoff/HT/2H ~5/19. Stable across feature/DP/calibration variants.
**Conclusion:** Confirms EXP-012 — detection signal is **not sharp** at warmup→1st-half and the halftime edges (ball
activity looks similar across them); **game-end is reliable** (activity stops). A trained density model alone plateaus
~4m. EXP-012's better 2.1m needed whistle + asymmetric density + crowd-energy + calibration, and still only 10/29 games
within 2m on all boundaries. **Practical use:** model is a recording-time SEED for the phase editor (better than the
offset play_windows seeds; game-end trustworthy), NOT accurate enough to auto-fill phases unverified. Phase editor
(`/static/phase-edit.html`) remains the reliable path.
**Follow-up (10s-precision attempt):** to hit a 10-second bar, tested a coarse-to-fine **kickoff fine-localizer** —
"ball at field-center, still, then burst of motion", on features derived from a reference model's outputs, in an
ORACLE +/-5min window around the human kickoff (`G:\ballresearch\kickoff_localize.py`). **FAILED: 172s MAE, 1/19
within 10s.** Those detections are too noisy to catch the placed-then-struck ball, and center-restarts (every goal kickoff) are ambiguous even in the
window. **Conclusion: 10s automated precision is NOT reachable from the ball-detection signal.** The only plausible
automated path is a trained **visual** kickoff/whistle model (big build, GPU, uncertain it reaches 10s — EXP-012 already
put sub-1m as hard). For true 10s precision, **human scrubbing in the phase editor is the reliable answer**
(frame-precise); auto-detection can only pre-seed game-end (~2m).
**Follow-up 2 (multi-blast-whistle hypothesis, 6 games):** tested "multi-blast = halftime/end" + temporal window
(`G:\ballresearch\whistle_test.py`, FFT whistle clusters w/ blast counts vs human HT/end). **Hypothesis NOT confirmed:**
the nearest **3+ multi-blast** cluster is **18-21 min** from the true HT/end (median 1125s/1295s) — i.e. 3+ clusters are
NOISE bursts in the 2-4.5kHz band (crowd/coaches/wind), they do NOT mark periods. BUT the nearest whistle cluster of
**any** count IS near the boundary: HT median 33s (4/6 within 60s, most ~23-33s), END median 43s (4/6 within 60s). So
whistle = a **coarse ~30-60s anchor**, not a 10s one, and blast-count doesn't discriminate (matches EXP-012's noise
finding). **Caveat:** the ~30s "error" may be partly human-label imprecision (manifest.db phases scrubbed to ~thumbnail
granularity) — if human GT is only ~30s-precise, 10s is unmeasurable against it and the whistle may already be at GT
precision. Untested refinement: isolate the period-end whistle by **duration/loudness** (long ref blast) not blast-count.

---

## EXP-BALL-15: does an anisotropic input squish corrupt Dahua labels from a reference model? — YES, ~16% (2026-06-26)

**Question:** does an aspect-distorting input resize, which squishes Dahua frames (50 of 73 trainable games)
vertically, materially move the top-1 ball detection behind labels from a reference model?

**Method:** 300 real frames from a done Dahua game (`flash__2024.05.10_vs_NY_Rush_away`), the same frames run
with the squished input vs an aspect-preserving input; compared top-1 in source px.

**Result:** on the 271 of 300 frames where both inputs gave a top-1 with conf ≥0.3, top-1 agrees within
15 px on **84%** (median 1.1 px), but on **~16%** of those the top-1 flips to a
**different object** (confident on both sides), plus a −8 px
systematic vertical bias that vanishes at correct geometry.

**Conclusion:** an aspect-distorting resize is a real label-quality hazard for Dahua games. This measurement
is the evidence behind the isotropic-resize rule for this repository's own preprocessing (DECISIONS 2026-06-26).

---

## EXP-BALL-14: far-band loss up-weighting (K4) vs control (K0) — NEGATIVE, far-weight HURTS (2026-06-26)

**Hypothesis:** Up-weighting the far ball's heatmap loss (`--far-weight 4`) makes the detector rank the far
ball as its argmax more often → higher far-recall. (The EXP-BALL-13 recipe, run to completion.)

**Method:** `G:\ballresearch\<run>\recall_train.py` on the GPU box. base=24 HeatmapNet, 58 training games
(N=8 curve games + the 6/15 human-label game, 232 ball labels), 30k steps, **3 seeds × {K4 far-weight=4, K0
control far-weight=0}** = 6 runs. Eval on the clean held-out Spencerport `spc_normal1` (normal/far-third) +
the hard split, meters R10/R15, vs the app viewport 0.748. Results in `recall.jsonl` (2 rows: K4, K0).

**Result (mean ± std over 3 seeds):**
| split | K4 far-weight | K0 control | App viewport |
|---|---|---|---|
| hard R15 | 0.239 ± 0.093 | **0.348 ± 0.018** | 0.11 |
| hard R10 | 0.163 | **0.277** | — |
| normal R15 | 0.039 ± 0.043 | **0.069 ± 0.052** | 0.748 |
| normal R10 | 0.015 | **0.030** | — |
| hard ceil15 | 0.723 | 0.749 | — |

**Conclusion: NEGATIVE — far-weight HURTS.** The K0 control (same data, no far-weight) **beats** K4 on BOTH
splits AND has far lower variance (hard std 0.018 vs 0.093; the K4 seeds swing 0.114–0.339). So far-band loss
up-weighting is harmful, not helpful — it destabilizes training without improving far-recall. The candidate
ceiling is unchanged (~0.72–0.75), confirming (again, per EXP-BALL-08..12) the bottleneck is **selection /
detector-recall**, not the loss shaping. K0's hard 0.348 ≈ the prior curve baseline (~0.39); normal 0.069
remains ~10× below the app viewport's 0.748 → the far/normal gap is NOT closable by a loss tweak.

**Implication / next:** abandon far-band loss weighting. The lever is **data — venue diversity** (more games).
Do NOT re-try loss-weighting variants
(this + D1 augmentation + D4 appearance-discrimination are all negative).

**Data:** `G:\ballresearch\<run>\recall.jsonl`, `recall_fw4.log` (`=== RECALL POINT K4/K0 ===`).

---

## EXP-BALL-13: targeted far-ball RECALL recipe — human labels + far-band loss + multi-seed (2026-06-24)

**Status: STAGED, NOT RUN.** Design + code complete and committed; the GPU launch is deferred until the
N=16 data-scaling curve finishes (Mark's decision: finish N=16 first, THEN run recall — one GPU on this box).
This entry is the design of record; it will be updated with RESULTS after the run. Nothing in this entry has
been executed on the GPU. The curve was confirmed byte-undisturbed at staging (orchestrator PID 3620 +
iter_run PID 21412 alive; `curve.jsonl` 4 rows N=1/2/4/8, N=16 mid-run).

**Why (what the curve proved, and what it did NOT):** the corrected data-scaling curve (EXP-BALL-02) shows
that adding games on the CURRENT recipe does NOT lift recall — held-out HARD R15 bounces
0.386 / 0.22 / 0.356 / 0.331 across N=1/2/4/8 and NORMAL R15 is flat-to-crashed 0.155 / 0.081 / 0.153 / 0.009
(N=8 collapsed on seed variance). The decomposition (EXP-BALL-08..12) localizes the wall precisely: on far
play the ball is in the detector's top-12 candidate set ~0.66–0.81 of the time, but is the per-frame ARGMAX
only ~13.5 % of the time (median 25.6 m off). DECISIONS 2026-06-24 ("stop selection engineering") concluded
the only path to reference-class far is **detector far-RECALL** — make the far ball the strongest peak. The
lever is the RECIPE, not data volume. This experiment changes the recipe along three opt-in axes.

**Hypothesis:** at least one of {fresh human labels on the failure cases, far-band loss up-weighting, reading
signal over seed variance} raises held-out far/normal R15 above the best curve row (HARD ~0.33–0.39,
NORMAL ~0.155) on the SAME held-out Spencerport eval the curve uses.

**Levers (all opt-in flags; the running curve is byte-unaffected because they default OFF and live in a NEW
runner, not the live `iter_run.py`):**
1. **Merge Mark's fresh human labels.** Two 6/15-game (`guzzetta__2026.06.15_vs_Irondequoit`) sets,
   verified counts (`action=="ball" and x is not None`): `heat_0615_normlowconf1` = **84 ball** (mid/near hard
   discrimination, the normal-field FP-on-player/shadow/goalmouth cases; every frame was pre-seeded with a hint
   from a reference model that Mark accepted or corrected — the record does not split the 84 by which),
   `heat_0615_gaps1` = **153 ball** (far, game-wide; a mix of hint-seeded frames Mark accepted or corrected and
   frames with no hint where Mark set the position). For this recall run (and its EXP-BALL-14 result) 6/15 is
   wired as a TRAINING game from its raw clip + the human-tightened polygon
   `det0615/field_polygon_0615.json` (`source: human_field_edit`) gated to Mark's active-play windows. NOTE:
   6/15 is not in the per-game label archive, so it is wired as a **human-label game** (labels = the
   two sets' accepted, corrected and set positions on the raw `…-raw.mp4`, decoded by global frame_idx — exactly the `build_heatmap_crops`
   game spec; human clicks are the high-value signal).
2. **Far-band loss up-weighting** — NEW opt-in flag `--far-weight K` on `training/train_v4_heatmap.py`
   (default `0` = the current uniform `w = 1 + 30·tgt` EXACTLY, so the curve is unaffected even if it
   re-imports). When `K>0`, the POSITIVE (ball-pixel) weight is scaled by `(1 + K·(1−depth))`, where
   `depth ∈ [0,1]` is the ball's normalized field depth (0 = far touchline / band top, 1 = near touchline);
   a far ball weighs up to `(1+K)×` a near ball, pushing the loss to make the far ball the strongest peak.
   `depth` is recorded per positive at crop-build time (`build_heatmap_crops(record_depth=True)`, additive
   index field, never gates which crops are written). Background weight (the leading `1.0`) is untouched.
3. **Multi-seed (2–3 seeds)** so the signal is read over the variance that crashed N=8 NORMAL to 0.009. The
   runner trains each {far-weight} config across seeds and reports mean ± spread on both splits.

**Eval = identical to the curve (apples-to-apples).** Same held-out Spencerport stretch `spc_stretch_s1.json`
+ `spc_poly.json`, frames 7900–11500, HARD = human far labels, NORMAL = human `spc_normal*`, metric =
`world_model.eval.evaluate_recall_metric` in METERS at R10/R15, reference baseline from the app viewport file —
reused VERBATIM from `iter_run.py`/`variant_train.py` (the recall runner shares the eval block). **CRITICAL:
`spc_normal1` (Spencerport) is the HELD-OUT eval and is asserted OUT of training** in both the repo entry
(`assemble_games` Spencerport-token guard + post-build assert) and the server runner (explicit exclusion +
assert), so no eval frame can leak into training.

**Baseline to beat (same eval):** best curve row HARD R15 ~0.33–0.39, NORMAL R15 ~0.155, the app viewport
HARD 0.11 / NORMAL 0.748.

**D1/D4 clearance (does this re-tread a failed experiment? NO — checked against the V4 heatmap failures):**
- **Failed AUGMENTATION (the "D1" augmentation entries — V4_HEATMAP_EXPERIMENTS variants I `aug3`+cutout
  "slightly hurt", H `sigma8` "no gain", and Jmot motion-channel "no help"):** those altered the INPUT
  pixels / channels / target blob. Far-band loss up-weighting touches **only the per-pixel loss weight by
  field position** and adds **human GT** — no augmentation, no new input channel, no sigma/blob change, no
  photometric/cutout transform. **NOT the failed augmentation experiment.**
- **Failed LEARNED-APPEARANCE-DISCRIMINATION (the "D4" entries — heavy random negative mining Jn8 8:1
  "destabilized focal training, made it worse"; the motion channel; the multi-task person-head concept):**
  those tried to teach ball-vs-distractor APPEARANCE via architecture/extra-negatives/extra-heads. This
  experiment changes **neither the architecture nor the negative-mining ratio** (HeatmapNet base24,
  `neg_ratio`/`neg_per_pos` unchanged from the curve) and adds **no person head**. Far-band weighting is a
  loss-reweighting by GEOMETRY (depth), and the human labels are GT, not mined hard-negatives.
  **NOT the failed appearance-discrimination experiment.** (The existing SAFE hard-negative cells in
  `iter_run.py` are also untouched and not extended.)
  Conclusion: both levers are distinct from D1 and D4; no overlap, no design change needed.

**Repo deliverables (this commit, branch `feat/homegrown-ball-detector` — generic detector-training features):**
- `training/train_v4_heatmap.py`: the `--far-weight K` flag (default 0 = byte-identical to the curve), the
  6/15 label-set wiring + 6/15-as-training-game (raw clip + human-tightened polygon, via `SET_POLYGONS`), and
  the held-out Spencerport training-exclusion guard + assert.
- `training/data_prep/heatmap_dataset.py`: `build_heatmap_crops(record_depth=...)` — additive per-positive
  field-depth metadata (default off → legacy index schema, curve unaffected).

**Server-scratch deliverable (NOT in the OSS repo, NOT executed):** `G:\ballresearch\<run>\recall_train.py`
— a recall variant of `iter_run.py` (a NEW file; the live `iter_run.py` is untouched). It builds the recall
dataset (the N=8 curve games' cached per-game crops + the two 6/15 human-label sets as a new
depth-recorded game), trains 2–3 seeds at the chosen `--far-weight`, and evals on the SAME held-out sets,
appending rows to `G:\ballresearch\<run>\recall.jsonl`. Staged; launches only after the curve frees the GPU.

**LAUNCH (deferred — run only after the curve's N=16 row appends and no curve process is alive):** see the
session report / `recall_train.py` header for the exact git-pull-on-server + launch commands (a SEPARATE
checkout `G:\ballresearch\recall_wt`, never the curve's `G:\v4bench\wt`).

---

## EXP-BALL-12: a simple smoothing baseline far-follow on OUR detector — selection-algo vs detector-is-the-wall (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows N=1/2/4 throughout). Scratch on the server (`G:\ballresearch\<run>\exp_ball_12.py` implementation +
`exp_ball_12_diag.py` decomposition + `exp_ball_12_mpp.py` geometry, `exp_ball_12.json`); only this doc is
repo-resident. `CUDA_VISIBLE_DEVICES=-1` — zero GPU compute, cached continuous candidate stream only, NO video
decode.

**Question (the decisive test EXP-BALL-08→11 set up):** every selector we tried is Viterbi-family (track_ball
0.153, perspective-scaled Viterbi 0.216) — all far below the app viewport (0.748) and the candidate
ceiling (~0.81). We had NOT tried a far-follow outside the Viterbi family: a simple smoothing baseline. Run it on OUR
detector's far output and find its ceiling: is selection the wall (→ jumps toward 0.748) or is our detector's
far output the wall (→ stays ~0.15–0.22)?

**Method (simple smoothing baseline + EXP-BALL-09 harness verbatim):** continuous champion-J far stream
`spc_stretch_s1.json` (3600 consecutive source frames [7900,11499], gap=1, 3600/3601 with a detection),
clean human `spc_normal1` GT (n=111, deduped vs HARD far), meters via `spc_poly.json` →
`build_field_geometry` → `evaluate_recall_metric` (identical to EXP-BALL-08/09/11). The baseline's
parameters were swept on a **DEV half** of the GT only (frames <9712, n=55); the single best config is frozen
and re-scored on the held-out TEST half (n=56) and on FULL (n=111).

**Frozen config (chosen on DEV, then frozen):** DEV R15 0.382; the initial config gives DEV 0.291 /
FULL 0.279. **Sensitivity is
benign:** over the 3×3 grid neighbourhood of the frozen config, FULL R15 ranges only 0.279–0.351 (spread
0.072) — a broad, flat optimum, not a knife-edge tune. An optional variant of the baseline adds a little
more (FULL R15 0.342 → 0.369).

**COMPARISON TABLE (spc far stream, clean human `spc_normal1` GT, meters, hits/N):**

| selector | R10 | R15 | median_m | hits/N (R15) |
|---|---|---|---|---|
| our detector's top-1, unsmoothed | 0.099 | 0.135 | 25.6 | 15/111 |
| track_ball (shipped) | 0.135 | 0.153 | 47.3 | 17/111 |
| perspective-scaled Viterbi (EXP-BALL-11) | 0.189 | 0.216 | 46.5 | 24/111 |
| **simple smoothing baseline (frozen config)** | **0.117** | **0.342** | **19.1** | **38/111** |
| simple smoothing baseline, optional variant | 0.189 | 0.369 | 19.6 | 41/111 |
| App viewport (camera framing) | 0.694 | 0.748 | 6.9 | 83/111 |

**DECOMPOSITION (`exp_ball_12_diag.py`) — feed the SAME baseline three inputs (isolates baseline vs detector):**

| input → baseline (frozen) | R10 | R15 | median_m |
|---|---|---|---|
| (C) our detector's top-1, NO smoothing (anchor) | 0.099 | 0.135 | 25.6 |
| (A) OUR detector output | 0.117 | **0.342** | 19.1 |
| (B) ORACLE per-frame pick (best top-12 cand), through the SAME baseline | 0.108 | 0.369 | 16.8 |
| (B′) ORACLE per-frame pick, NO smoothing (= candidate ceiling) | 0.595 | **0.811** | 8.0 |

Our detector's top-1 meters-err to GT: median **25.6 m**, p25 17, p75 33; only **13.5 %** within 15 m.

**KEY READ — BOTH knobs move, but neither reaches the reference model; the decomposition explains why.**
1. **The selection ALGORITHM was genuinely hurting us on far.** Replacing the meters-Viterbi + teleport gate
   with the simple smoothing baseline **more than doubles R15: 0.153 → 0.342** (and beats the EXP-BALL-11
   perspective-scaled fix 0.216). The Viterbi/teleport machinery was actively *suppressing* recoverable far
   recall (it traps on a distractor and forbids re-acquiring the ball — EXP-BALL-11). So a chunk of the far
   collapse was a selection-algorithm artifact, recoverable by simplifying. Median err also drops 47→19 m.
2. **But the baseline is itself a ~16–19 m-error floor — it CANNOT reach 0.748.** The oracle decomposition
   is decisive: a **perfect** per-frame selector scores R15 **0.811** with NO smoothing (the candidate
   ceiling), yet pushing that same perfect selection **through the baseline collapses it to 0.369**. The
   baseline *lags and averages away* the ball's true far position (it trades
   point precision for smoothness), so even given perfect detections it lands ~16 m off. Our detector-fed
   baseline (0.342) is already near that baseline-imposed ceiling (~0.37–0.41). The baseline is not a path to a
   precise far point; the app viewport's 0.748 is its **viewport** score (camera centre within ~15 m of the ball — a framing measure, not a point estimate), a
   much looser target than a point estimate.
   (Our detector's argmax-err median is 25.6 m / 13.5 % in-15 m.)

**THE EXPLICIT DECISION — it is BOTH, but the dominant remaining wall is the DETECTOR, not the selector.** The
baseline did NOT "jump toward 0.748" (it reached 0.342, ~2.2× below) and did NOT merely "stay ~0.15–0.22"
(it cleanly beat both Viterbi variants). The honest read is two-part: **(a)** the shipped meters-Viterbi/
teleport selector was over-engineered for far play and a radically simpler smoothing baseline roughly
DOUBLES far recall — so **simplify the shipped tracker on the far band** (ship the simple baseline, or at
minimum drop the teleport gate, behind a far-band flag); but **(b)** that only buys ~0.15→0.34, and the oracle
shows that through this smoothing baseline even a perfect selector drops from 0.811 to 0.369, so more selection
work through it does not help; our detector's far top-1 is only 13.5 % ball-centred (median 25.6 m off). **Our
judgement: the main remaining lever is detector far-RECALL** (raise the per-frame top-1/ceiling
quality), which is exactly what the venue-diversity curve + the new far-label sets target — NOT additional
selection engineering. Selection simplification is a real, cheap, modest win to bank; detector far-recall is
the lever that actually closes the gap.

**Near/mid regression check (does the EXP-BALL-11 perspective-scaled fix regress near/mid?) — geometric, cheap;
empirical A/B deferred (no GPU/decode).** A direct near/mid A/B of perspective-scaled-Viterbi vs shipped
`track_ball` is **NOT cheaply available**: the only near/mid GT venue (6/15 `heat_0615_normlowconf1`, 84 balls,
y median 686 — genuinely mid/near) has only the `det0615` stream, which is **stride-20 (not the gap=1 continuity
the tracker's transition/motion terms require) and carries NO MOG2 motion blobs**. A continuous gap=1
candidate+motion dump over a near/mid range would need a GPU/decode pass (forbidden — curve owns the GPU) →
**marked a FOLLOW-UP.** The cheap available evidence is geometric and is reassuring: the fix scales the
smoothness budget + teleport ceiling by **local meters-per-pixel**, and m/px falls steeply with field depth —
measured on both venue geometries: FAR ≈ 0.15 m/px, MID ≈ 0.04–0.07, NEAR ≈ 0.01–0.02 (4–15× smaller than far).
So near/mid the per-candidate scale factor is small (and with EXP-BALL-11's `max(scale,1)` guard, effectively
unchanged) — the fix does NOT loosen association near/mid, where the far-only "correct candidate looks like an
impossible teleport" pathology cannot arise (a few px of motion = tenths of a metre, far under any gate). By
construction the fix is far-band-only and cannot manufacture far-style distractor jumps near/mid; an empirical
confirmation awaits a continuous near/mid candidate stream.

**BONUS hypothesis (flagged, NOT tested — no GPU inference run):** far recall may partly depend on OUR
detector's **operating input resolution**. Our far argmax centring (13.5 % in-15 m, median 25.6 m) is the
binding wall; whether a different input resolution would raise OUR detector's far argmax is a plausible
**detector-side experiment for a future session** (it would need GPU inference, so it is only a hypothesis
here, not a result).

**Caveats (unchanged from EXP-BALL-08/09/11):** candidate stream is champion-J (the only CONTINUOUS far dump;
no continuous reference-label far stream exists without GPU/decode), so this measures the baseline on champion-J's
far output; `spc_normal1` is geometrically far-third GT (this is a far-play head-to-head); meters is the fair
metric (px-radius flatters/penalises by far-corner geometry). The verdict is robust to the stream choice: the
gap to 0.748 and the oracle-through-baseline collapse hold on any detector output of this far-recall quality.

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before AND after;
curve.jsonl byte-unchanged (14:59:02, 1384 B, 3 rows N=1/2/4); all analysis ran on CPU from the cached
candidate stream + container metadata only (no decode, no GPU).

---

## EXP-BALL-11: WHY the tracker does nothing on far play — the meters-smoothness/teleport prior traps it (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows N=1/2/4 throughout; `curve_gpu.flag=8`, GPU 70–76% on the curve's N=8 training, untouched). Scratch on
the server (`G:\ballresearch\<run>\exp_ball_11.py` diagnosis + `exp_ball_11_ab.py` prototype,
`exp_ball_11*.json`); only this doc is repo-resident. `CUDA_VISIBLE_DEVICES=-1` — zero GPU compute, cached
candidate stream only, no video decode.

**Question (the open thread from EXP-BALL-08/09):** EXP-BALL-09 showed the `track_ball` temporal tracker adds
almost nothing on continuous far play (argmax R15 0.135 → tracked 0.153 vs candidate ceiling 0.81) and the
Kalman step HURTS recall (bare rerank 0.180 → +Kalman 0.153). WHY? **Hypothesis:** the reranker's
smoothness/Viterbi cost is computed in METERS; in the far field a tiny pixel error = a huge meters error, so the
meters-smoothness prior treats the CORRECT far candidate as an implausible "jump" and suppresses it.

**Method (instrument the real run, exactly the EXP-BALL-09 harness):** replayed the production
`reranker.track_ball` on the cached continuous far stream `spc_stretch_s1.json` (3600 consecutive frames, top-12
candidate peaks + MOG2 motion/frame) scored on the clean human `spc_normal1` GT (111 far balls, meters, via
`spc_poly.json` geometry). Re-ran the reranker's Viterbi verbatim while keeping the cost/back tables (SANITY:
reproduces the production numbers exactly — bare-rerank 0.180, track_ball 0.153, argmax 0.135). For each GT frame
where the ball IS in the top-12 but the pick is wrong (the recoverable-miss set), logged, for the correct-far
candidate (closest top-12 cand to GT, ≤15 m) vs the chosen candidate: the emission terms (score / static-
persistence / motion) AND the **incoming Viterbi transition cost** (the meters-smoothness term) from the chosen-
path predecessor, plus whether the correct candidate was **teleport-forbidden** (`d_m > max_jump·gap`).

**Reranker cost recap (the thing under test):** emission `−α·score + static_w·persistence − motion_w·motion`;
**transition `(d_meters / (vmax·gap))²`** with `vmax=2.5 m/frame`, and a **hard teleport gate that REMOVES any
candidate with `d_meters > 6 m/frame` from the lattice** (`continue`).

**DIAGNOSIS (n=111 GT; 83 recoverable = ball in top-12; 63 of those picked wrong = the analyzed misses):**

| measure (of the 63 recoverable misses) | count | frac |
|---|---|---|
| **correct far candidate TELEPORT-FORBIDDEN from the chosen predecessor** (`d_m > 6 m`) | **52** | **0.825** |
| correct candidate's meters-displacement to the chosen predecessor | median **67 m**, p75 92 m, max 116 m | — |
| of those forbidden, displacement >30 m (predecessor already wildly off the ball) | 42 / 52 | 0.81 |
| of those forbidden, displacement just over the 6 m ceiling (≤15 m) | 3 / 52 | 0.06 |
| meters-per-pixel over the far stream (median / p90 / max) | 0.088 / 0.10 / 0.19 | — |

**HYPOTHESIS CONFIRMED — with a sharper mechanism than first stated.** It is not merely that the smoothness
*cost* is high for the correct far candidate; the **hard teleport gate hard-EXCLUDES it** in 82.5% of misses.
And the displacement that trips the gate is median **67 m** — far over the 6 m ceiling — because the chosen
meters-smooth track has **already locked onto a low-meters-velocity DISTRACTOR and drifted ~67 m off the ball**;
when the real far ball reappears in the candidates, the 6 m gate forbids "jumping back" to it. So the meters
prior does two compounding things in the far field: (1) it prefers a smooth-in-meters distractor path over the
real far ball (whose apparent meters-velocity is high/jumpy because meters-per-pixel is ~0.09–0.19 there), and
(2) its teleport gate then traps the track on that distractor and blocks far re-acquisition. Only 6% of the
forbidden cases are "ball genuinely moved a bit, a few px tipped it just over 6 m" — the dominant failure is the
distractor-trap cascade, which is the meters-displacement problem at root.

**PROTOTYPE A/B (diagnosis cleanly indicated a fix → built it; server scratch, behind a flag, shipped
`reranker.py` default UNTOUCHED). Same cached far stream, clean `spc_normal1` GT, meters, n=111:**

| variant | R10 | R15 | med_m | hits/111 |
|---|---|---|---|---|
| argmax (reference) | 0.099 | 0.135 | 25.6 | 15 |
| **V0 `track_ball` (production)** | 0.135 | **0.153** | 47.3 | 17 |
| V0r bare rerank (meters, 6 m gate) | 0.153 | 0.180 | 67.5 | 20 |
| **Va perspective-scaled budget+teleport (bare)** | **0.189** | **0.216** | 67.0 | **24** |
| **Va perspective-scaled + Kalman** | 0.189 | **0.216** | **46.5** | 24 |
| Vc loosen-only (max(scale,1)) + Kalman | 0.162 | 0.180 | 46.8 | 20 |
| Vb pixel-space association (bare) | 0.108 | 0.153 | 72.1 | 17 |
| Vb pixel-space + Kalman | 0.126 | 0.162 | 51.2 | 18 |

The fix that wins: scale the smoothness budget AND teleport ceiling **per-candidate by the local meters-per-
pixel** (a far candidate gets a proportionally larger meters budget), so a correct far association is no longer
an "impossible teleport." **R15 0.153 → 0.216 (+0.063, +41% relative; 24 vs 17 hits)**; Kalman then helps here
(cuts median 67→46 m without losing recall — unlike on the meters baseline where it hurt, EXP-BALL-09).
Pixel-space association (Vb) did NOT beat it (0.153) → the fix is "scale the meters budget by perspective," not
"abandon meters." Loosen-only (Vc) underperforms full scaling.

**CONCLUSION / honest read:** the hypothesis is CONFIRMED and points cleanly to a perspective-variance-weighted
association fix that gives a real but **modest** far gain (0.153→0.216). It is NOT a solution: 0.216 is still
~3.5× below the strong app viewport (0.748) and well below the candidate ceiling (~0.81). Loosening the
association recovers a fraction of the recoverable far misses but **selection remains the dominant unsolved far
bottleneck**, and the evidence points to higher detector RECALL as the real far lever. **Recommended next experiments, ranked:**
(1) **detector far-recall** is lever #1 (raise the ceiling, not just selection) — the venue-diversity curve +
the new far-label sets target exactly this; (2) ship the perspective-scaled association as a far-band flag and
re-A/B once a reference-label (not champion-J) continuous far stream exists; (3) revisit the static-persistence /
distractor-trap directly (the meters-smooth Viterbi *prefers* the static distractor before the teleport gate
ever fires — a stronger distractor repellent may matter more than the gate). **Caveats (unchanged from
EXP-BALL-09):** champion-J continuous stream (not the N-curve reference-label checkpoint — no continuous reference-label far
stream exists without GPU/decode); `spc_normal1` is geometrically far-third GT (this is a far-play head-to-head).

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before AND after;
curve.jsonl byte-unchanged (14:59:02, 1384 B, 3 rows N=1/2/4); `curve_gpu.flag=8` — N=8 trained on the GPU
throughout (70–76% util) and was not touched; all analysis ran on CPU from the cached candidate stream.

---

## EXP-BALL-10: is the selection collapse FAR-ONLY or WHOLE-GAME? — mid/near GT `heat_0615_normlowconf1` (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows N=1/2/4 throughout; `curve_gpu.flag=8` — N=8 trained on the GPU the whole time and was not touched).
Scratch on the server (`G:\ballresearch\<run>\exp_ball_10.py` + `exp_ball_10_seldecomp.py`,
`exp_ball_10*.json`, vis crops `_exp10_vis_*.png`); only this doc is repo-resident.
`CUDA_VISIBLE_DEVICES=-1` — **zero GPU compute, NO video decode** (candidate stream + GT only).

**Question (Mark's standing one, the gap EXP-BALL-08/09 left open):** EXP-BALL-08/09 measured the detector on
`spc_normal1` (top-1 R15 0.153, ceiling 0.66) — but that GT turned out to be geometrically **far-third only**
(all 113 balls y 7–392 of 2160). So the named "selection collapse" was only ever proven on FAR play. Mark
labeled a clean **mid/near** GT on the 6/15 Heat game — `heat_0615_normlowconf1` (84 ball labels, EXP-BALL-05's
hard-NORMAL set; every frame was pre-seeded with a hint from a reference model, which he accepted or
corrected). Is the collapse FAR-ONLY (→ system is close to the reference model in bulk mid/near play) or
WHOLE-GAME (→ selector overhaul mandatory)?

**GT — genuinely mid/near (the contrast that makes this informative):** `heat_0615_normlowconf1\labels.json`
(`action=="ball" and x is not None`): **84 ball** labels (+ 15 not_visible + 12 out_of_play = 111 adjudicated of
116 strips). **y min/p25/median/p75/max = 186 / 486 / 680 / 1115 / 2107**, mean 810 — spans the WHOLE field
depth, vs `spc_normal1` where 100% were y<392. Band split: **far (y<392) 18/84 (21%); mid (392–1080) 43/84;
near (y≥1080) 23/84; "NORMAL" (y≥700) 41/84**. x 61–7633 (full width). Vision-verified (saved+Read PNGs, magenta
ball marker): near f3140 (y2107) = a large crisp white/pink ball at players' feet; mid f5200 (y570) = small ball
in a goalmouth scene; far f5900 (y313) = small ball among players upper-third — a true near/mid/far spread.

**Detector identity + the reference-model baseline (BOTH are caveats — state them up front):**
- The ONLY continuous candidate stream for 6/15 is `det0615\ball_dets_0615.json`, produced by `detect_0615.py`
  = **the reference model's raw detector** (raw per-frame, top-20 candidates/frame, source
  px), NOT the reference-label N-checkpoint and NOT v4 champion-J. It carries **top-K candidates** `[cx,cy,conf]`
  conf-descending → a candidate **ceiling IS computable**. Re-running the *reference-label* detector on 6/15 needs
  GPU/decode (forbidden — curve owns the GPU; no reference-label 6/15 stream exists; no F: archive entry). So this
  measures **the reference model raw per-frame detector's** top-1 recovery + ceiling on mid/near balls — a DIFFERENT
  detector than EXP-BALL-08's reference-label detector, but the SAME *selection* failure mode (argmax-of-candidates).
- **The app's camera framing (viewport; the 0.748 baseline in EXP-BALL-08) is UNAVAILABLE for 6/15.** The 6/15
  broadcast render crashed: the `.mp4.jsonl` viewport sidecar covers only **f1..1078 (t 0–54.5s)** — ZERO
  overlap with the GT frames (3140..102120). So the reference-model baseline here is **RAW DETECTION (argmax)**, which
  is the same stream as "det top-1". (On `spc_normal1` EXP-BALL-08 scored this same reference-raw detection at
  R15 **0.000** on far balls — the anchor.)

**Method:** reused the EXP-BALL-08 harness verbatim — `world_model/geometry.build_field_geometry` on the
human-tightened 6/15 polygon (`det0615\field_polygon_0615.json`, 10 pts, `human_field_edit`) →
`world_model/eval.evaluate_recall_metric` in **meters** (homography `valid=True`, R10/R15). All 84 GT ball
frames are stride-20 aligned and have an exact entry in `ball_dets_0615.json` (0 absent). Top-1 = max-conf
candidate (argmax); ceiling = ball within R of some top-12 (and top-20) candidate. Pixel R=40 reported as a
transparency check.

**Decomposition (reference-raw detector, meters, n=84 unless noted):**

| metric | ALL (84) | FAR y<392 (18) | MID 392–1080 (43) | NEAR y≥1080 (23) |
|---|---|---|---|---|
| **detector top-1 recovery (argmax)** R15 | **0.464** (39/84) | 0.222 (4/18) | 0.465 (20/43) | **0.652** (15/23) |
| detector top-1 R10 | 0.345 (29/84) | 0.222 (4/18) | 0.302 (13/43) | 0.522 (12/23) |
| detector top-1 median err | 18.3 m | 67.6 m | 17.5 m | **7.4 m** |
| **detector candidate ceiling (top-12)** R15 | **0.845** (71/84) | 0.833 (15/18) | 0.814 (35/43) | 0.913 (21/23) |
| candidate ceiling (top-20) R15 | 0.905 (76/84) | 0.889 (16/18) | 0.907 (39/43) | 0.913 (21/23) |
| **Reference model (RAW DETECTION = det top-1)** R15 | 0.464 | 0.222 | 0.465 | 0.652 |
| App camera framing (viewport) | N/A — render crashed @ f1078, no GT overlap |
| **selection success P(top-1 hit \| ball in top-12)** R15 | 0.549 (39/71) | **0.267** (4/15) | 0.571 (20/35) | **0.714** (15/21) |
| nearest-candidate median (detection floor) | 2.4 m | 3.1 m | 3.5 m | 0.5 m |

**Compare to `spc_normal1` (far): det top-1 0.153, ceiling 0.66, selection-recovery 0.22.** reference-raw on
`spc_normal1` far = 0.000 (EXP-BALL-08).

**KEY READ — selection recovers strongly with field depth.** The candidate **ceiling is uniformly high (0.81–0.91)
across ALL bands** and the nearest-candidate median is tiny (0.5–3.5 m) everywhere → **detection is NOT the wall
in any band; the ball is almost always among the top-12 candidates.** What changes with depth is **selection**:
P(argmax = the ball | ball is in top-12) climbs **0.267 (far) → 0.571 (mid) → 0.714 (near)**. Far-third selection
(0.27) is the same collapse `spc_normal1`/EXP-BALL-09 named for the reference-label detector (its selection-recovery was
0.22 on far); near-field selection (0.71) is nearly 3× better. So the far selection collapse is real and venue/
detector-independent (the raw reference detector collapses far exactly as the reference-label detector did), and it **does not extend to mid/near
play** — there the same per-frame detector's argmax lands on the ball the majority of the time (top-1 R15 0.61 in
the NORMAL band, 0.65 near, median 7.4 m near).

**VERDICT — FAR-ONLY (far-dominant), NOT whole-game.** Mid/near top-1 recovery is dramatically HIGHER than far
(near 0.652 vs far 0.222 R15; mid 0.465), driven by selection success rising 0.27→0.71 while the candidate ceiling
stays flat-high — i.e. the selector breaks specifically in the far third (small ball + many same-pixel-size
distractors), not across the whole game. In bulk mid/near play a per-frame argmax detector is already much closer
to "right", and the EXP-BALL-08/09 "0.15 collapse + selection is the wall" headline is a **far-third phenomenon**,
not a uniform whole-game failure. **A selector overhaul is high-value FOR THE FAR THIRD specifically; it is NOT
mandatory for mid/near play.** Hits/N for every cell are in the table above.

**Caveats (flag all):** (1) **Detector identity** — this is the **reference model's raw detector**, NOT the
reference-label checkpoint; a true reference-label-detector-vs-reference-model head-to-head on 6/15 is impossible without GPU/decode (no reference-label
6/15 stream exists). The selection metric (argmax-of-candidates) is the same failure mode, and reference-raw's far
collapse (0.27 recovery / 0.22 R15) matches the reference-label detector's far collapse on `spc_normal1` (0.22 / 0.153), so the
far-vs-near *trend* is robust; the absolute mid/near reference-label number is still unmeasured. (2) **The reference-model baseline
is RAW DETECTION, not VIEWPORT** — the 6/15 render crashed, so there is no tracked-camera baseline; the "reference model"
row here equals det top-1 (it is the same stream). The strong app viewport baseline (0.748 on `spc_normal1`)
has no 6/15 analogue. (3) **GT y-distribution** — genuinely mid/near (median 680, 21% far) but it is an
active-learning set of hard cases, so it over-samples hard/ambiguous mid/near cases vs a
random mid/near sample — if anything that BIASES the recovery numbers DOWN, strengthening the FAR-ONLY verdict.
(4) **Meters** via the valid 6/15 homography (reproj OK); px-R40 numbers (much lower, e.g. top-1 7/84) are a
sanity check — far-corner px-radius badly flatters/penalizes per geometry.py's docstring, so meters is the fair
metric, as in EXP-BALL-08/09.

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before AND after;
curve.jsonl byte-unchanged (14:59:02, 1384 B, 3 rows N=1/2/4); `curve_gpu.flag=8` — N=8 trained on the GPU
throughout and was not touched; this analysis ran entirely on CPU from the cached candidate stream (no decode).

---

## EXP-BALL-09: full system = detector + `track_ball` temporal tracker on the CLEAN `spc_normal1` GT, head-to-head vs the app's framing (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows N=1/2/4 throughout; `curve_gpu.flag=8`, GPU on the curve's N=8 training, untouched). Scratch on the
server (`G:\ballresearch\<run>\exp_ball_09.py` + `exp_ball_09.json`, diagnostic `diag_09.py`); only this doc
is repo-resident. `CUDA_VISIBLE_DEVICES="-1"` — zero GPU compute, candidate stream only, no video decode.

**Question (Mark's standing one, carried from EXP-BALL-08):** EXP-BALL-08 pinned the detector's clean-GT loss
on **selection** (per-frame top-1 R15 0.153 vs candidate ceiling 0.658, vs the app viewport 0.748). What does
the FULL system — detector + the `track_ball` temporal selector (`world_model/reranker.py`:
action_density_prior → rerank[static-persistence + motion-support + meters-smooth Viterbi] → kalman RTS +
occlusion-coast) — deliver on this SAME clean human `spc_normal1` GT (111 far-third balls, Spencerport,
meters), head-to-head vs the app viewport's 0.748? track_ball caps ~0.58 on the 5 cherry-picked reference-loses clips;
it had never been scored on this continuous clean GT.

**Continuity path taken (path 2 — tracker over continuous stream, score on labeled frames):** the
`spc_normal1` GT frames are sparse (113 ball labels @ ~every-4th, frames 9464–10016), but the candidate stream
`G:\ballresearch\spc_stretch_s1.json` is **fully CONTINUOUS** — 3600 consecutive source frames [7900,11499],
gap=1 everywhere, **12 detector J-peaks (x,y,score) + 20 MOG2 motion blobs per frame**, all 113 GT frames
present. So track_ball ran over the full continuous stream (it needs the temporal continuity) and was scored
ONLY on the 111 clean `spc_normal1` GT frames (deduped vs HARD far human labels — same n=111 as EXP-BALL-08).
Reused the EXISTING `tracked_eval.py` harness logic verbatim (suppress_static_candidates →
`reranker.track_ball(suppressed, geom, motion=action)` → `evaluate_recall_metric` in meters) and the SAME
field polygon/geometry EXP-BALL-08 used (`spc_poly.json` → `build_field_geometry`). No detector re-run.

**CANDIDATE-SET CAVEAT (stated plainly, it bounds the read):** the only CONTINUOUS candidate dump that exists
is `spc_stretch_s1.json`, dated 2026-06-18 — its J-peaks are the **v4 champion-J heatmap detector**, NOT the
curve's N=4 reference-label checkpoint. (`iter_run.py` only consumes this file's `video`+`polygon`+`lo/hi` and
re-infers the curve model at labeled frames; EXP-BALL-08 re-inferred N=4 on the sparse memmap cache, which is
NOT continuous, so it cannot feed a tracker.) On this champion-J stream the detector's own argmax top-1 R15 =
0.135 and candidate ceiling R15 = 0.811 — close to but not identical to N=4's 0.153 / 0.658. So the
tracking-gain question is answered **internally consistently on one stream** (argmax → tracked → ceiling all
from the same champion-J candidates); the N=4 row is carried as the reference anchor. The verdict is robust to
this: the gap is enormous on either detector.

**Results — comparison on clean `spc_normal1` GT (meters, n=111):**

| system | R10 | R15 | median_m |
|---|---|---|---|
| detector top-1 (EXP-BALL-08, **N=4** reference-label checkpoint) | 0.072 | 0.153 | 26.9 |
| detector argmax (THIS stream, champion-J) | 0.099 | 0.135 | 25.6 |
| **detector + track_ball (THIS, champion-J stream)** | **0.135** | **0.153** | **47.3** |
| detector candidate ceiling (N=4, EXP-BALL-08) | 0.604 | 0.658 | — |
| detector candidate ceiling (THIS stream, top-12) | 0.595 | 0.811 | — |
| App viewport (camera framing) | 0.694 | 0.748 | 6.9 |

**Diagnostic (`diag_09.py`) — WHY tracking barely moves:**
- bare `rerank` (pre-Kalman) R15 = **0.180**; adding `kalman_smooth` RTS/coast → R15 **0.153** (and median
  67.5 m → 47.3 m). So the Kalman step de-jitters (lower median) but on this dim far-ball play it averages a
  mostly-wrong track and does NOT add recall — it slightly LOWERS R15. The peak of the full pipeline here is
  the bare reranker at 0.18, still nowhere near the ceiling.
- **Selection-recovery rate = 0.222.** The true ball is within 15 m of some top-12 candidate in **90/111**
  frames (≈ the 0.811 ceiling), but the reranker's pick is also within 15 m in only **20/90** of those. The
  temporal context (static-persistence + motion + smoothness) recovers the right candidate only ~1 in 5 times.
- The tracked path is NOT degenerate/stuck — picks span x 2154–7381, y 120–1479 (the whole field band); it is
  genuinely roaming among distractors, just rarely landing on the dim far ball. (Nearest-candidate-to-ball
  median = 8.0 m, p25 0.2 m — detection is fine; selection is the wall.)
- Note: `track_ball`'s action-density prior was **OFF** (no per-frame player boxes are dumped for this
  stretch). That term gave +5 pts viewport recall in EXP-31 — a possible (small) future lever, not run here.

**VERDICT — does temporal tracking close the selection gap / reach the reference model / exceed the ceiling? NO on all
three.** On the clean continuous `spc_normal1` far GT, detector + `track_ball` delivers **R15 = 0.153**
(R10 0.135, median 47 m). It does **not** close the selection gap — it improves on per-frame argmax by only
~0.02 R15 (argmax 0.135 → tracked 0.153) and stays far below the candidate ceiling (0.811 this stream / 0.658
N=4): the tracker is leaving ≥0.5 of recoverable recall on the table, the SAME selection failure EXP-BALL-08
named. It does **not** approach the app viewport's 0.748 (it is ~5× worse; the app viewport median 6.9 m vs tracked
47 m). It does **not** exceed the per-frame ceiling (tracking across no-candidate frames does not net-recover
here — bare rerank 0.18 is the high-water mark and Kalman coast slightly hurts recall). And it is **consistent
with — actually well BELOW — the prior "track_ball maxed ~0.58" claim**: that 0.58 was on 5 hand-picked
reference-loses clips at the **viewport R=15 m** scale; on this continuous clean far-play GT the same tracker
scores 0.153. So the "0.58 ceiling" does not generalize to continuous normal/far play — it was clip-selected,
exactly the "track_ball's 0.58 was cherry-picked" caveat from the tracker/selection finding. **Bottom line:
the full system (detector + track_ball) does NOT beat the app's framing (0.748) on this clean GT — selection remains the
unsolved bottleneck, and the temporal tracker as configured recovers only ~22% of the candidates the ball is
actually in.** Caveat unchanged from EXP-BALL-08: `spc_normal1` is geometrically far-third GT, so this is a
far-play head-to-head; true near/mid discrimination still needs the labeled `heat_0615_normlowconf1` set.

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before AND after;
curve.jsonl byte-unchanged (14:59:02, 1384 B, 3 rows N=1/2/4); `curve_gpu.flag=8` — N=8 trained on the GPU
throughout and was not touched; this re-score ran entirely on CPU from the cached candidate stream.

---

## EXP-BALL-08: HONEST normal-play number — re-score the reference-label detector on Mark's CLEAN human `spc_normal1` GT (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows throughout; GPU stayed 60-67% / 1770 MiB on the curve's N=8 training). Scratch on the server
(`G:\ballresearch\<run>\reeval_clean_full.py` + `inline_full.py`, `reeval_clean_N04.{json,log}`); only this
doc is repo-resident.

**Question (carried from EXP-BALL-03 / the two 2026-06-24 DECISIONS entries):** the curve's NORMAL split was a
confounded reference-derived proxy (confident reference-model detections near the app viewport, no on-field test → ~45%
off-field, ceiling-capped, circular vs the reference model). Mark has now FULLY labeled the clean human set `spc_normal1`
(`D:\training_data\far_label\spc_normal1\labels.json`: **113 `ball` + 26 `not_visible`, all `source:human`,
submitted 14:03–14:15 UTC today**). How much of the reported "NORMAL R15 ≈ 0.15 collapse" is a real model gap
vs an eval artifact?

**Method:** CPU venv `G:\v4bench\wt\.venv`, `CUDA_VISIBLE_DEVICES=-1` + `dev=cpu` (zero GPU compute). Used the
**N=4 checkpoint** (`run_N04/best.pt`, the latest COMPLETE curve row; N=8 was mid-run — untouched). Live PyAV
decode of the 8K H.265 stretch **segfaults** (0xC0000005) on this box, so re-scored from the pre-decoded
`spc_eval_cache` (rebuilt via the proven sequential-PyAV `build_eval_cache.py` to cover all 113 spc_normal1
frames; 626 want-frames, 8.5 min, exit 0). Scored top-1 (argmax) + candidate ceiling (top-12 peaks) for the
detector, the reference model's own raw max-conf **detection** (`spc_normal_dets.json`), and the app's **viewport**
(the app viewport file, = where the camera actually pointed), all in METERS via `evaluate_recall_metric`.

**KEY TIMELINE FINDING — the curve already self-corrected at N=4.** N=1 (eval 10:03) and N=2 (11:52) ran
*before* the labels existed → confounded proxy. **N=4 finished at 14:59, AFTER labeling (14:15)**, so the
EXP-BALL-03 wiring made N=4's NORMAL split ALREADY use the human `spc_normal*` GT (`n_normal=111`,
`ac_R15=0.748` — the viewport value, not the circular 0.958). My independent CPU re-score reproduces N=4's
NORMAL row **exactly** (top1 R15 0.153, ceil R15 0.658), confirming the curve row is honest.

**KEY GT FINDING — `spc_normal1` is geometrically FAR-third, not near/mid "normal play".** All 113 human balls
sit at source-y 7–392 (median 271) of 2160 → top ~13–18% of frame, near the far touchline (x 1991–4934). So
despite the "normal" name, when Mark labeled this Spencerport stretch (9464–10016) the ball was in the FAR
third the whole time. This clean GT therefore tests far-ball localization and overlaps the HARD regime — it is
NOT a near/mid-field discrimination test. (EXP-BALL-03 assumed this stretch was near/mid-field; it isn't.)

**Results (N=4 checkpoint, meters):**

| split (GT) | n | det top-1 R10 | det top-1 R15 | det ceil R10 | det ceil R15 | app-viewport R15 | reference-rawDet R15 |
|---|---|---|---|---|---|---|---|
| **NORMAL_clean** (human `spc_normal1`) | 111 | 0.072 | **0.153** | 0.604 | **0.658** | **0.748** | 0.000 |
| NORMAL at curve N=4 (human `spc_normal1`, same GT as the row above) | 111 | 0.072 | 0.153 | 0.604 | 0.658 | 0.748 | — |
| NORMAL_confounded ORIGINAL (curve **N=1**, pre-label proxy, n=283) | 283 | 0.028 | 0.155 | 0.367 | 0.629 | 0.958 | — |
| HARD (human far, curve N=4) | 236 | 0.339 | 0.356 | 0.593 | 0.712 | 0.110 | 0.411 |

**Decomposition on the CLEAN GT (N=4):** detector top-1 R15 = **0.153**, candidate ceiling R15 = **0.658**,
the app viewport R15 = **0.748**. So of the gap to a perfect 1.0: detection ceiling loses 0.34 (the ball is
in the candidate top-12 only 66% of the time) and **selection loses another 0.50** (ceiling 0.658 → top-1
0.153) — selection (picking the ball OUT of the candidates) is by far the dominant failure, exactly as the
prior "selection is the unsolved bottleneck" finding said. The app's viewport (0.748) beats the detector's
top-1 (0.153) **and** its ceiling (0.658) on this clean far GT.

**reference-baseline nuance (important, non-circular):** the reference model's *raw max-conf detection* scores **0.000** on
this clean GT — on these frames its highest-conf raw output is a low-conf (0.2–0.5) FALSE POSITIVE parked at
the far-right (~6058,609) while the true ball is at (3500,100). Its raw top-1 scores 0.000 here while the app's
**viewport** (the app's camera centre, a different stream) is the fair baseline for what the app delivers:
its camera centre is within ~15–25 m of the human-labelled far ball (R15 0.748). The confounded proxy's `ac_R15=0.958` was the
circular artifact: its GT was confident reference-model detections near the app viewport, and the app viewport was then scored against that GT.

**VERDICT — was the 0.15 collapse an artifact? NO, the detector's normal number is REAL, not an eval
artifact.** On Mark's clean human GT the detector's normal/far-play top-1 R15 is **0.153** — statistically
close to the N=1 proxy-GT number (0.155). The two differ in both checkpoint (N=1 vs N=4) and GT (proxy vs
human), so this does not isolate the effect of cleaning the GT; it does show the detector's normal number is
low on clean GT too. The proxy's circularity did
affect the **comparison**: the app viewport's 0.958 on the proxy is circular (the proxy GT was gated on that same viewport), and its score on clean GT
is 0.748 (a different scoring set, so the size of the inflation is not isolated). The
ceiling moved 0.629 (N=1, proxy) → 0.658 (N=4, human); with both checkpoint and GT changed, the cause is not isolated. So the headline "the reference-label detector collapses on normal-ish play while
the app's framing scores far higher" survives clean GT — and the decomposition pins the cause on **selection, not detection or a GT
artifact** (ceiling 0.658 ≫ top-1 0.153). Caveat to weigh next: `spc_normal1` turned out to be far-third GT,
so this confirms the collapse on FAR-ish play but still leaves true near/mid-field discrimination only
partially tested — the hard-NORMAL human set `heat_0615_normlowconf1` (EXP-BALL-05, mid/near band) is the GT
that would close that gap once labeled.

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before+after; curve.jsonl
unchanged (14:59:02, 1384 B, 3 rows N=1/2/4) — N=8 was training on the GPU throughout (61% util) and was not
touched; the re-score ran entirely on CPU from the memmap cache.

---

## EXP-BALL-07: SAME-VENUE far-ball visibility — 6/10 vs 6/15, both at Parma Town Hall Park (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve/labels. Did NOT disturb the running curve (orchestrator
PID 3620, iter_run PID 19452 both alive before+after; curve advanced N=2→N=4 written, training N=8; GPU 13% /
520 MiB — untouched). Scratch on the server (`G:\ballresearch\<run>\contrast_cmp_parma\`); only this doc is
repo-resident. Snapshotted `det0610\ball_dets_0610.json` → `ball_dets_0610_contrast_snap.json` before reading.

**Why:** EXP-BALL-06 answered "did the 6/15 contrast calibration help far-ball visibility?" by comparing PRE-cal
6/04 (Irondequoit, **Camp Eastman Way**) vs POST-cal 6/15 (Irondequoit, **Parma**) — but the venues, sun, and
grass all differed, so the gain was NOT attributable to the calibration. This experiment removes the venue
confound: **PRE-cal 6/10 vs Lakefront** and **POST-cal 6/15 vs Irondequoit are BOTH at Parma Town Hall Park,
same Reolink camera, both evening kickoffs** (dir-name capture starts 18:31:10 vs 18:27:13 — ~4 min apart in
clock time and only 5 days apart in the season, so sun elevation is ~identical → sun-angle is a weak confound
here, unlike 6/04). The 6/10 detections that EXP-BALL-06 said didn't exist now do
(`det0610\ball_dets_0610.json`, 5733 frames, completed 6/24 15:50).

**Method:** CPU venv `G:\v4bench\wt\.venv`, PyAV decode. PRE far balls from confident 6/10 reference-model dets
(`ball_dets_0610_contrast_snap.json`, `{frame:[[cx,cy,conf]]}`, source 7680x2160); POST far balls from Mark's
reviewed far labels (hints he accepted or corrected, plus positions he set; `D:\training_data\far_label\heat_0615_gaps1\labels.json`, action=="ball"). 360x360
ball-centred crops + 1200x600 context crops. Quantitative proxies = EXP-BALL-06's: Rec.601 luma on a tight ball
patch (r≤9) vs a close grass annulus (r 16-42) → `lum_delta` (ball−grass mean), `grass_std`, `cnr`
(lum_delta/grass_std), `peak_delta` (brightest ball px − grass mean). **Every crop vision-checked with a magenta
ball-centre marker overlay before its metric was trusted.**

**Key finding 1 — the PRE side is data-starved (honest blocker):** of **30** confident (conf≥0.55) 6/10 far
detections vision-screened across cy 200-680, only **~3 were genuine ball-on-grass**. The rest are FALSE
POSITIVES on white field lines / the centre-circle arc, players, the referee, spectators, or empty grass — the
exact FP-attractor classes from the reference-label-filtering finding. So a clean 6-pair matched set could not be
built from 6/10 dets; this in itself confirms the reference model is weak in the far third at this venue.

**Key finding 2 — metrics on the verified-clean (quality-A) ball-on-grass crops:**

| cy | game | dLum | grassStd | cnr | peakD | vision |
|----|------|------|----------|-----|-------|--------|
| 462 | PRE 6/10 | +6.0 | 22.5 | 0.27 | 77.5 | white ball on sunlit grass |
| 497 | PRE 6/10 | +0.6 |  9.6 | 0.07 | 85.1 | white ball on grass (ball luma ≈ bright grass) |
| 334 | POST 6/15 | +27.0 | 60.9 | 0.44 | 136.4 | crisp white ball, bright grass |
| 348 | POST 6/15 | +14.3 | 15.9 | 0.89 | 111.8 | isolated white ball on sunlit grass |
| 497 | POST 6/15 | −11.5 | 18.6 | −0.62 | 84.9 | white ball but on very-bright sunlit grass; ball's shadowed underside reads darker |

A-only means: **PRE** dLum +3.3, peakD 81.3, cnr 0.2, grassStd 16.1 / **POST** dLum +9.9, peakD 111.0, cnr 0.2,
grassStd 31.8. (One PRE crop cy337 is quality-B — ball adjacent to a player, snap unreliable — excluded from
means.) The directly-matched **cy497 pair** (both clean, same cy): PRE dLum +0.6 / peakD 85.1 vs POST dLum −11.5
/ peakD 84.9 — essentially a wash.

**Interpretation (be honest about the proxy):** the far ball is only ~5-8 px, so the patch-MEAN proxies
(lum_delta, cnr) are unstable to ±3 px centring error and to whether the local grass is sun-lit or shadowed —
they do NOT robustly separate PRE from POST. The more centring-robust `peak_delta` is consistently higher POST
(111 vs 81), and by eye the POST balls are crisper bright-white spheres on lighter green turf. BUT POST's grass
is also brighter and ~2x more textured/striped (grassStd 32 vs 16), so CNR is flat (0.2 both) and the one clean
same-cy pair (cy497) is a wash. So the quantitative signal is mixed/weak, not a clean POST win.

**Confounds remaining even with venue controlled:** (1) **Auto-exposure / auto-gain + weather** — the camera's
AE and the evening's cloud/haze differ between the two dates; POST grass being brighter+more textured is as
consistent with a brighter/clearer evening (or AE) as with the calibration. (2) **Asymmetric label sources** —
POST uses Mark's reviewed labels (hints he accepted or corrected, plus positions he set); PRE uses the reference-model dets that are mostly FPs in the far third, so the PRE sample is
both smaller and selected by a detector that struggles exactly here (survivorship: the few PRE balls that ARE
real may be the easier/brighter ones). (3) cy497 PRE happens to sit on very bright sunlit grass, dragging its
dLum to ~0 — small-N sensitivity to grass illumination. N is tiny (3 PRE / 3 POST clean).

**Conclusion / verdict:** **Even with the venue confound removed (both Parma, same camera, near-identical sun),
the data do NOT cleanly show the far ball is more visible against grass post-calibration. LOW confidence in a
real calibration effect.** Directionally POST balls look a bit crisper and peak brighter (peakD 111 vs 81), but
patch-mean contrast/CNR is flat, the one clean same-cy pair is a wash, and the gain is fully confoundable by
auto-exposure / evening-light / brighter-grass differences plus the asymmetric (human-vs-FP-laden-detector) label
sources. This is a more honest NULL-ish result than EXP-BALL-06's "directionally helps": controlling venue
*shrank* the apparent effect. To actually isolate the calibration we'd need PRE+POST frames with matched
auto-exposure / identical lighting (e.g. two halves of the SAME game, or locked-exposure test footage) — visibility
alone, eyeballed off two different evenings, can't carry the claim.

**Artifacts (`G:\ballresearch\<run>\contrast_cmp_parma\`):** 6 ball crops (`{PRE,POST}cal_*_cy*.png`, 3 each),
6 context crops (`*_CONTEXT_*.png`), `COMPARISON_pre_vs_post_parma.png` (labelled side-by-side w/ metrics),
`crop_index.json` (per-crop verified centres + metrics), `picks.json`.

## EXP-BALL-06: Did the 6/15 camera contrast calibration make the far ball more visible? (2026-06-24)

**Hypothesis:** Mark's 2026-06-15 Reolink contrast calibration improves far-ball-vs-grass separability vs a
pre-calibration game (same opponent Irondequoit, same camera).
**Method:** CPU-only, read-only. Matched far-ball crops (small cy = far third, near far touchline) from PRE-cal
6/04 (`guzzetta__2026.06.04_vs_Irondequoit`, detections from the F: archive, `ball_track.json`)
and POST-cal 6/15 (`heat__2026.06.15_vs_Irondequoit_away`, Mark's reviewed far labels (accepted or corrected hints plus positions he set)
`D:/training_data/far_label/heat_0615_gaps1/labels.json`). 6 pairs matched by cy
(113/230/334/462/563/623). Full-res 360×360 ball-centered PNG crops + one 1200×600 context crop per game →
`G:/ballresearch/<run>/contrast_cmp/`. Vision-checked each; quantitative proxy = ball-patch vs surrounding-grass
annulus on Rec.601 luma (lum_delta, grass_std, CNR, peak_delta).
**Result:** Mean over 6 matched crops — PRE 6/04: CNR 0.34, dLum +7.8, peakD 54.8, grassStd 24.8;
POST 6/15: CNR 1.42, dLum +21.8, peakD 89.2, grassStd 52.1. POST ball is brighter relative to grass on every
grass-backed crop; its higher grassStd (textured/striped sunlit Parma turf) depresses the CNR ratio but the raw
ball-vs-grass luminance gap is clearly larger. Vision: on the clean ball-on-grass crops (cy230, cy334) the POST
ball is a crisp white sphere popping off bright light-green turf; the matched PRE crops sit on darker/shadowed
grass where ball luma ≈ grass luma (the ball reads mainly by shape, not brightness).
**Confounds (state plainly):** (1) DIFFERENT VENUE — 6/04 at "21 Camp Eastman Way" (dimmer evening sun, darker
deep-green grass, dark tree-line) vs 6/15 at "Parma Town Hall Park" (brighter low sun, lighter striped turf). So
lighting+grass differ, NOT just the calibration. (2) Top-row crops (cy113) are ball-airborne-against-trees in BOTH
games — background is dark foliage, not grass, so their high CNR is a background artifact, exclude from the
ball-vs-grass read. (3) Two PRE picks (cy230, cy623) and one PRE (cy563, ball-in-keeper's-hands) are
tracker-derived conf-0.05 detections that look imprecise/possibly-false on inspection; PRE far labels are noisier
than 6/15's human labels. (4) One POST crop (cy462) is a goalmouth — ball partly against the white net, the only
POST crop where it's harder to isolate (net confound, not grass). No clean same-venue pre-cal reference exists
with ball detections (6/10 vs Lakefront at Parma has none; not pursued).
**Conclusion:** The POST-cal 6/15 far ball IS more visible against grass on matched crops — both by eye and by
ball-vs-grass luminance gap (dLum +22 vs +8, peakD 89 vs 55). LOW-TO-MODERATE confidence that this is the
*calibration*: the venue/lighting difference (brighter sun + lighter turf at Parma) plausibly accounts for much or
all of the gain, and 6/04 is not a same-venue control. Directionally consistent with the calibration helping, but
NOT cleanly attributable. A same-venue (Parma) pre-cal game with ball detections would be needed to isolate the
calibration effect.
**Artifacts:** `G:/ballresearch/<run>/contrast_cmp/` — 12 ball crops (`{PRE,POST}cal_*_cy*.png`), 2 context
crops (`*_CONTEXT_*.png`), `picks.json`, `crop_index.json` (per-crop metrics).

## EXP-BALL-05: 6/15 hard-NORMAL active-learning label set `heat_0615_normlowconf1` (2026-06-24)

**Status:** DONE — set built + served + vision-verified. Additive, CPU-only; did NOT disturb the running
curve (orchestrator + iter_run), the `detect_0615.py` pass (which finished naturally during this work,
5408/5408), or Mark's `heat_0615_gaps1`/far labeling. Scratch on the server (`G:\ballresearch\`); only docs
are repo-resident.

**Why (the bottleneck this targets):** as read at the time, our detector beat the app's framing on FAR/hard balls (the reference model's raw detections, 0.411, stay ahead) but scored low on the NORMAL split (later found to be far-third only, EXP-BALL-08) —
the corrected curve's rows show it: NORMAL R15 = 0.155 (N=1) / 0.081 (N=2) on the pre-label proxy set, where the app viewport's 0.958 is circular (EXP-BALL-08); on the later human-labelled `spc_normal1` set, our N=4 detector scores 0.153 vs the app viewport's 0.748; HARD R15 = 0.386 / 0.22 vs the app viewport 0.11. The unsolved gap is normal-field *discrimination*
(true ball vs players/shadows/corner flags/goalmouth clusters), not far-ball recall. So the most valuable
active-learning GT right now is human labels on **hard-NORMAL** frames — ball in the mid/near field. This is the producer side of the EXP-BALL-03 normal-eval fix:
not just honest eval GT (`spc_normal1`), but hard *training/AL* GT on a real production game (6/15 Reolink,
first post-contrast-calibration game). (6/15's labels were training data in the EXP-BALL-13/14 recall run of
2026-06-26; from EXP-BALL-20, 2026-07-02, 6/15 is a held-out evaluation game.)

**Method:** **116** mid/near-field frames (NORMAL band, below the far third the existing FAR sets cover)
from 6/15's active play, excluding the 53 `heat_0615_gaps1` frames (frame span 1980-102120). Every
frame is **pre-seeded with a hint from a reference model**; Mark accepts it (C) or corrects it by clicking.

**Output:** `D:\training_data\far_label\heat_0615_normlowconf1\` — 116 full-frame (7680x2160) strips
(~5.4 MB each) + `manifest.json`. Manifest marks `band:"normal"` and **`far_cut:0`** so the labeler classifies
NO frame as "far": these are reached via the **Next-unlabeled (U)** sweep / the pending auto-advance fix, NOT
the far (F) sweep (`isFar()` needs hint_y ≤ FARY≤480; ours are >700). `firstUnlabeled`/`gotoUnlabeled` have no
far/seeded gate, so every selected frame is reachable today; the pre-seeded hint still renders (dashed arrow).

**Verification (live server, no restart):**
- `GET http://127.0.0.1:8642/api/far-label/heat_0615_normlowconf1` → 200, n_frames=116, band=normal,
  far_cut=0; set appears in `/api/far-label` list; `/strip/{i}` for first/mid/last → 200 image/jpeg ~5.4 MB.
- **Vision check (per the verify-label-semantics rule):** overlaid the seeded hint + tightened polygon +
  NORM_Y line on 4 frames spread across the game and Read them. Confirmed: all hints in the NORMAL mid/near
  band, on-field, inside the human polygon; hard cases — f1980's hint
  fires on a yellow-shirt player while the true ball sits far-right on the ground (a real FP-on-person the
  labeler will correct); f29280 at a player's feet/shadow; f70900 at a player by the corner
  flag; f102120 in a goalmouth scramble. These ARE the discrimination-bottleneck cases = the point.
- All protected jobs alive after the work: orchestrator (3620), iter_run/curve (280), and detect_0615
  finished cleanly on its own (DONE, 5408/5408). curve.jsonl unchanged by this work (N=1,2 rows pre-existing).

**Ready-to-click URL for Mark:**
`https://<annotation-server>/static/far-label.html?set=heat_0615_normlowconf1`
(use the **U / "Next unlabeled"** sweep — these are NORMAL, not far; C to accept the pre-seeded hint, click to
correct, N not-visible, O out-of-play).

**Conclusion:** 116-frame hard-NORMAL AL set built on the real 6/15 game, complementing the FAR
`heat_0615_gaps1` set. Once labeled it gives the first human GT on the detector's actual failure mode
(normal-field discrimination) for a production Reolink game — the highest-value labeling available now.

---

## EXP-BALL-04: 6/15 Irondequoit active-play windows persisted + wired into the active-play filter (2026-06-24)

**Status:** DONE. Additive; did NOT disturb the running curve, `detect_0615.py`, or Mark's `heat_0615_gaps1`
labeling. Scratch lives on the server (`G:\ballresearch\`); only docs are repo-resident.

**Goal:** persist Mark's exact active-play windows for `heat__2026.06.15_vs_Irondequoit_away` in the
canonical per-game store and wire them into the active-play filter so the full far-label rebuild and 6/15's
training data exclude warmup/halftime/post-game.

**Windows (Mark's YouTube timestamps; raw `…-raw.mp4`, 108160 frames @ a *measured* 19.815 fps):**
kickoff 1:36→f1902, halftime 41:36→f49459, half-end 48:53→f58117, game-end 1:28:55→f105714.
ACTIVE PLAY = `[1902,49459) ∪ [58117,105714)` (88.0% of the recording). Recomputed and confirmed against the
container (`av`: `average_rate=19.8149`, `frames=108160`, `duration=5458.5 s`) — matches Mark's frames.

**Where persisted (the EXISTING mechanism — no new format invented):** `G:\ballresearch\play_windows.json`,
the canonical active-play store for 2026 games (which have no `manifest.db`). It is consumed by
`gamedata_sources.play_windows()` (the standard per-game accessor: `manifest.db` human `game_phases` for
2024/25 → falls back to this JSON for 2026), and by the research training scripts. Entry keyed **`guzzetta__2026.06.15_vs_Irondequoit`** — the detections-archive dir convention all
existing entries use (Heat archives carry the legacy `guzzetta__` prefix; the registry id is
`heat__…`). Schema matches existing GT entries: `{fps, start, half_start, half_end, end, windows:[[a,b],…]}`.

**fps deviation (documented, intentional):** existing 2026 entries store frames as `seconds × 20` (an integer
`FPS=20` proxy in `add_play_windows.py`). 6/15's raw video is genuinely 19.815 fps, so its windows are stored
at the **true fps** (verified above). These raw-frame indices equal the archive global-frame space (concat of
the 19 segments), so they line up with the `iter_run.py` consumer's `base+f` global index without conversion.

**Wiring:**
1. **Far-label builders** `build_0615_set.py` (full) + `build_0615_set_partial.py` (partial): added an
   AUTHORITATIVE window gate — `active &= {f : inplay(f)}`, reading the windows from the canonical
   `play_windows.json`; any frame outside Mark's windows is hard-excluded. Builders compile clean; NOT re-run (Mark
   is labeling the partial set — the full rebuild waits for `detect_0615.py` to finish).
2. **Training scripts:** no code change needed; they read `play_windows.json` by exact key.

**Verification (read-only; nothing perturbed):**
- Dry-run `inplay()` on the requested indices: f1000 excluded, f5000 included, f52000 (halftime) excluded,
  f70000 included, f106000 excluded — all PASS. Boundaries half-open as specified (1902 in / 49459 out /
  58117 in / 105714 out).
- All three protected processes alive after the work: orchestrator (PID 3620), iter_run/curve (15576),
  detect_0615 (3628); detect_progress advanced 25980→27980; `curve_gpu.flag=2` unchanged.

**Conclusion:** 6/15's active play is now canonical and consumed by the existing filter with one source of
truth. The full `heat_0615_gaps1` rebuild will exclude non-active frames with no further changes. Backups: `play_windows.json.bak_0615_*`, `build_0615_set*.py.bak_winsgate_*`.

---

## EXP-BALL-03: Make the curve's NORMAL eval honest — human normal-play GT (2026-06-24)

**Status:** investigation DONE + fix wired + new human-label set built and served (awaiting Mark's clicks).
Scratch lives in `G:\ballresearch\<run>\` (NOT in repo). Does NOT disturb the running corrected curve.

**Problem (carried from EXP-BALL-02):** the curve's NORMAL split is confounded. NORMAL GT =
confident reference-model detections near the app viewport (**no on-field test**); of 283 such "normal" balls
**128 (45%) are off-field and/or outside the eroded eval band-mask** (EXP-BALL-02; an earlier version of
this entry said "120 (42%) inside the field polygon", which conflicts with that count) → the detector is
structurally unable to fire on ~45% of
"normal" targets and the NORMAL ceiling is capped ~0.55 regardless of model quality. So the NORMAL number
is partly an artifact, not a real weakness. (HARD/far split is clean — 236 human far-label frames, ≈92%
in-mask — and trustworthy: detector R15 ≈ 0.39 vs the app viewport 0.11; the reference model's raw detections score 0.411 there, EXP-BALL-08.)

**Question for this session:** can Mark's EXISTING hand-labels stand in as honest continuous NORMAL-play GT,
or is a NEW label set needed?

**Method:**
1. Inspected all `spc_clip1..5` + `spc_diverge` labels.json/manifests. They ARE dense + continuous
   (1 label every 4 source frames = ~5 fps, `ball` + `not_visible` actions, human-clicked), so they look
   like good GT — BUT the ball positions are all in the **far third** (y 104–604 of a 2160-tall frame;
   the far-label tool targets the balls the reference model loses). Vision-verified (saved+Read PNGs with the
   labeled ball + polygon drawn) 3/3 sampled frames — spc_clip2 f8435, spc_clip3 f9019, spc_clip4 f10909
   — every one is a small **far ball** near the far touchline / far goal, NOT a near/mid-field normal ball.
   The curve already ingests these as the HARD split (236 in-window frames, all from spc_clip2/3/4 +
   spc_diverge). **There is NO human GT for near/normal-play balls anywhere.**
2. Therefore: **a genuinely new normal-play set IS needed** (fork B). The existing labels correctly serve
   HARD; the NORMAL split has no honest human GT to use.

**Action taken:**
- **Built a new human-label set `spc_normal1`** with the SAME canonical tool that made `spc_clip*`
  (`G:\ballresearch\farlabel_clip.py`, full-frame strips + manifest the running annotation server serves
  from `D:\training_data\far_label\`). Stretch = **Spencerport frames 9460–10020** (sample=4 → 141 frames)
  — a continuous active-play segment INSIDE the curve's eval window [7900,11500], in the clean gap between
  spc_clip3 (ends 9447) and spc_clip4 (starts 10909), full app viewport coverage (camera pans the
  whole field, vp_x 2134–7024), so the stretch was expected to be near/mid-field normal play (EXP-BALL-08: the labelled balls turned out
  to be far-third only). URL for Mark:
  `https://<annotation-server>/static/far-label.html?set=spc_normal1`. Verified
  `GET /api/far-label/spc_normal1` → 200 with 141 frames on the live server (PID 7520, jared clone).
- **Wired the NORMAL split to prefer human `spc_normal*` labels** in `iter_run.py` AND `reeval_clean.py`
  (server scratch): HARD ingestion now excludes `spc_normal*`; NORMAL GT uses human `spc_normal*` labels
  when present, else falls back to the old reference-derived proxy (so the running curve is NOT broken before
  Mark labels). The orchestrator launches a fresh `iter_run.py` per N, so the moment `spc_normal1` is
  labeled, the next N (and any `reeval_clean.py` re-run) reports an HONEST NORMAL number with no further
  code change.

**Result:** Fork = **B (new labels needed)**. New normal-play eval set `spc_normal1` (141 frames) built and
served; NORMAL eval wiring made human-GT-first with graceful fallback. Once Mark labels the 141 frames the
curve's NORMAL R15 becomes interpretable for the first time and the venue-diversity question (does NORMAL
R15 rise with N?) can be answered honestly.

**Conclusion:** The `spc_clip*` "Spencerport human labels" are FAR-ball GT (correctly HARD), not normal-play
GT — confirmed by vision + the y-distribution. The honest NORMAL fix is one new ~141-frame human pass on a
near/mid-field stretch, not re-using existing labels. NORMAL numbers stay non-interpretable until then.

---

## EXP-BALL-02: Corrected data-scaling / venue-diversity curve (2026-06-24)

**Status:** corrected curve RE-LAUNCHED and running (server GTX 1060). Prior `curve.jsonl` (N=1..16,
6/19–6/23) is **INVALID** — see method. Scratch: `G:\ballresearch\<run>\` (NOT in repo).

**Hypothesis (carried from the reference-label plan + the prior "normal-play gap" finding):** the reference-label
detector wins big on far/hard balls but collapses on normal play; the open question is whether the
normal-play bottleneck is **venue diversity** (more games/venues) vs capacity/quantity. The curve
trains HeatmapNet (base24, no-aug, fixed 30k-step budget so only DATA DIVERSITY varies) on N = 1,2,4,8,16
archived reference-labelled games and evals in **meters** on the held-out Spencerport stretch (frames
7900–11500), split HARD (human far labels) vs NORMAL, vs the reference-model baseline.

**Method / what was found this session:**
1. **Verified the *previous* session's polygon fix is real:** `resolve_polygon()` (canonical
   `gamedata.polygon(gd.resolve(gid))` → v4_fields date+opp → manifest.db) resolves **16/16** archived
   games (15 via gamedata, 1 via v4_fields). The old fuzzy date+opp resolver matched only ~4 (archive
   games are named `guzzetta__*`/`flash__*`; polygon dirs are `heat__*`).
2. **BUT discovered a SECOND, independent bug that invalidated the entire `curve.jsonl`:** the curve
   rows N=1..16 were produced by an **older `iter_run.py`** (run 6/23 06:44, before the fix finished at
   6/23 21:24). Its run logs show 12/16 games hit `"NO polygon … skip"` and **N=16 actually trained on
   only 4 games** (`train roots (4 games)`, 44 segment-games, 20,303 labels). So every "data-scaling"
   point trained on ~4 games regardless of N — the curve was flat **by construction**, not because
   venue diversity doesn't help. `"NO polygon … skip"` does not even exist in the current code.
3. **DRYRUN of the CURRENT `iter_run.py` on all 16 games → resolves 16/16, 140 segment-games, 52,367
   labels** (+992 human overrides, 94,215 hard-negative false-fires). Confirmed the fix end-to-end
   before relaunch.
4. **Found the NORMAL-split eval is confounded** (the headline metric was partly an artifact): the
   curve's NORMAL GT = confident reference-model detections near the app viewport —
   **no on-field test.** Of 283 normal GT balls, **128 (45%) are off-field and/or fall
   outside the eroded eval band-mask** (cluster at the far-right sideline corner, x 6826–7430). So the
   detector is structurally unable to fire on ~45% of "normal" targets → ceiling capped at ~0.55,
   independent of model quality. HARD (human) GT is clean (92% in-mask) and trustworthy.

**Result:** Prior curve quarantined to `curve.jsonl.buggy4games_20260624_081941`. Corrected curve
relaunched 2026-06-24 08:19 via the detached orchestrator; N=1 confirmed training (GPU 27–72% util,
loss 0.012 @ step 2k). HARD numbers from the buggy curve already show the **real, trustworthy** signal:
detector R15 ≈ 0.39 vs **the app viewport 0.11** on hard/far balls — our detector beats the app's framing there (the reference model's raw detections score 0.411, EXP-BALL-08). NORMAL
numbers from the buggy curve are NOT interpretable (4-game training + confounded GT).

**Conclusion:** The venue-diversity question is **still open** — it was never honestly tested (curve
trained on 4 games). The corrected 16-game curve will answer it. Separately, the NORMAL eval must use a
**clean on-field + in-band GT** before its numbers mean anything (a CPU re-eval harness, `clean_eval.py`,
quantifies the artifact: raw_normal vs clean_normal=155). Two distinct bugs (fuzzy resolver; stale
binary) silently gutted the curve — re-verify game-count from the run log (`train roots (N games)`),
never trust the curve row alone.

---

## EXP-008: Field-boundary model pipeline (2026-06-11)

**Hypothesis:** A small in-house CNN can predict the 10-point field polygon closely enough — IoU ≥ 0.90 vs the reference labels, gate agreement ≥ 90%, per-point error ≤ ~8px in 768×384 — to serve as a drop-in ONNX for the field step.
**Training labels:** labels from a reference model over Reolink footage. **Model:** ResNet18 dual-head, placement split, heavy augmentation; exported to ONNX with the field step's I/O signature (parity checked). Corpus: ~33 Reolink games (7680×2160) from `D:/soccer-cam-storage`, ~9 venues, Heat-heavy plus a few Flash; Dahua footage excluded.
**Result (2026-06-12, GPU server):** 1,000 labels from a reference model over 21 Reolink games → 8 placement clusters (1 Flash + 7 Heat), split train=688 / val=66 / test=246. ResNet18, early-stopped epoch 87 (best epoch 72, val pixel error 15.1 px ≈ 2% of 768 width). Held-out **test** (davis + hilton): overall IoU 0.64, gate-agree 0.84 — but per-cluster: **davis_park IoU 0.79**, **hilton_high_school IoU 0.32**. Export parity vs the reference labels on representative frames: **IoU 0.936, gate-agree 1.00**, mean per-point delta 20.6 px; drop-in through unmodified `field_detector.py` verified (20/20), checkpoint-vs-ONNX deviation 0.25 px.
**Conclusion:** Works on normal grass venues (davis 0.79, representative-frame parity 0.94) — a viable v1 drop-in. The 0.90 bar is not met *overall* because hilton_high_school is an **American-football turf field** (yard lines, glare) where the reference labels themselves are unreliable (mean_score 0.43, zero gate-pass frames) — out-of-distribution, not a model defect. Per-point: near-center (pt 2) best (9.7 px), intermediates/corners worst (pt 1: 32.9 px). Next: exclude football-field venues or add human-corrected labels for anomalous venues; more venues would raise the floor. Winning backbone: resnet18. (Later status: the v2 field model was trained on labels from a reference model; it is not open-released, and v3 — human-set polygons only — replaces it.)
**Artifacts:** under `F:/training_checkpoints/field_outline/`, run `training/runs/field_kpts_v1/`.
**Code:** `training/field_outline/`, `training/cli/*_field_outline.py`

## EXP-007: Game phase detection from multi-ball patterns (2026-03-30)

**Hypothesis:** Warmup/halftime/postgame have multiple scattered ball detections; active play has a single ball trajectory.
**Method:** `game_phase_detector.py` — 30-second rolling windows, count frames with >3 concurrent detections spread >500px apart. Phase transitions at multi-ball/single-ball boundaries.
**Result:** Generated manifests for 9 games. Most games show clear warmup→first_half→halftime→second_half→postgame progression.
**Conclusion:** Works for standard games. FAILS for tournaments — sub-game breaks detected as single long halftime. Multi-game recordings need per-sub-game phase detection.
**Data:** `F:/training_data/game_manifests/{game_id}.json`

## EXP-006: Far-field gap detection across all rows (2026-03-30)

**Hypothesis:** ONNX trajectory gaps (missing detections between linked positions) exist in r1/r2 too, not just r0.
**Method:** `exp_allrow_gaps.py` — trajectory linking + gap detection on all tile rows.
**Result:** 19,239 gaps total. r0: 6,967, r1: 9,491, r2: 2,781. r1 has the most gaps.
**Conclusion:** Gap filling should target all rows, not just far-field. r1 (mid-field) is the biggest opportunity.
**Data:** `F:/training_data/experiments/exp_allrow_gaps.json`
**Code:** `training/experiments/exp_allrow_gaps.py`

## EXP-005: Targeted frame diff at gap positions (2026-03-29)

**Hypothesis:** Frame differencing at ONNX gap positions (where ball should be but wasn't detected) will find missed balls with fewer false positives than blind frame diff.
**Method:** `exp3b_fullscale.py` — seek to each gap frame in video, extract small region around predicted position, check for motion blob matching ball size/circularity.
**Result:** 4,570 verified motion candidates, 1,565 high-confidence (size 15-200px², circularity >0.5, on-field).
**Conclusion:** Gap-guided targeting dramatically reduces false positives vs blind frame diff. 797 Sonnet-verified as real balls.
**Code:** `training/experiments/exp3b_fullscale.py`

## EXP-004: ONNX trajectory gap mining (2026-03-29)

**Hypothesis:** When ONNX detects a ball in r0 in frames N and N+2 but not N+1, the ball is likely still there in N+1 — the model just missed it.
**Method:** `exp1_onnx_gaps.py` — gap mining on the r0 labels (labels from a reference model).
**Result:** 11,425 gap candidates across 9 games (avg 1,269/game).
**Conclusion:** Gaps are real and frequent. Most gaps are 1-3 frames — brief occlusions or model uncertainty.
**Data:** `F:/training_data/experiments/exp1_onnx_gaps.json`
**Code:** `training/experiments/exp1_onnx_gaps.py`

## EXP-003: Blind frame differencing for small balls (2026-03-28)

**Hypothesis:** Motion-based detection (frame differencing) can find small balls that ONNX misses at far-field distances.
**Method:** `frame_diff_detector.py` — compute frame diff on r0 tiles, filter by circularity >0.5 and area 15-300px², link into trajectories (min 3 frames, path >30px).
**Result:** 31,000 "moving" trajectories in 200 frames — overwhelmingly player motion, not balls.
**Conclusion:** FAILED as standalone approach. Player motion dominates. Needs: (1) player mask subtraction, (2) ONNX gap guidance to focus search, (3) tighter circularity/size filters.
**Follow-up:** EXP-005 used gap-guided targeting and succeeded.
**Code:** `training/data_prep/frame_diff_detector.py`

## EXP-002: Sonnet Vision QA for label quality (2026-03-27)

**Hypothesis:** Sonnet can reliably verify whether a tile crop contains a soccer ball.
**Method:** `label_qa_prep.py` generates 3x2 composite grids of tile crops. Sonnet classifies each as BALL/NOT_BALL. Batched at ~100/hr to stay within budget.
**Result:** 4,042 positive tiles reviewed: 33.4% true positive, 29% false positive. 4,333 negative tiles: 0.6% false negative rate.
**Conclusion:** Sonnet is excellent at confirming negatives (99.4% accuracy) and good at catching false positives. Positions r1_c5, r1_c6, r2_c4 have highest FP rates (sun glare, poor detection).
**Data:** `F:/training_data/label_qa/report.json`

## EXP-001: Tracker parameter sweep (2026-03-25)

**Hypothesis:** Optimal Kalman filter parameters for ball tracking can be found via systematic sweep.
**Method:** `review_packets/tracking_lab/experiment_log.md` — sweep gate distance (50-500px), max_miss frames (10-120), process noise, on one game segment.
**Result:** Best: gate=300, max_miss=90 achieved 95.2% coverage (frames with tracked ball / total frames).
**Conclusion:** Large gate + high persistence works for panoramic view where ball can move fast between frames. Prediction quality matters more than tight gating.
**Data:** `review_packets/tracking_lab/experiment_log.md`

## EXP-000: Label filtering heuristics (2026-03-22)

**What:** the March bootstrap labels (labels from a reference model) were cleaned of obvious false
detections before training.
**Result:** 759K → 462K detections kept (568K → 488K label files).

## EXP-PHASE-17: human-confirmed truncation re-run (NTFY overload) (2026-07-02)

**Goal (Mark):** truncation is undetectable from signals (no reliable schedule; field-dip / block-
onset / asym all overlap real vs truncated — see EXP-PHASE-16 follow-up), so capture the one bit the
human knows via a context-answerable NTFY tap, then re-run detection with it. NTFY allows **3 action
buttons** (verified against docs.ntfy.sh: "up to three user actions"); the game-start ping already
uses all 3 (Yes/No/Not-a-Game), so **overload "Yes" on the 0:00 question = "game already in progress"
= truncated_start** (no 4th button needed).

**Detector change:** `fuse_phases(..., truncated_start=, truncated_end=)` + `detect_phases(...)`
passthrough. A truncated recording's game body IS the whole file, so truncation forces
`localize=False` (no game-block localization past a missing edge) and pins the missing boundary to the
file edge: `truncated_start` → KO=0 (+ `ko_trustworthy=True`, human-confirmed), `truncated_end` →
END=dur. HT/2H (and the un-truncated edge) stay `_fuse_core`-detected. Non-truncated path is
byte-identical (defaults False; fixtures assert `times` only — 10/10 green).

**Validated on the box (cached combined signals + human GT):**
- 06.06-Fairport (trunc-start): baseline KO **5:23** → **0:00** (exact); HT −2s, END −4s.
- 05.09 (trunc-start): baseline HT **43:38 / +9min garbage**, 2H 46:51 → truncated **HT 34:07 (−4s),
  2H 43:38 (+0s)**, KO 0:00 — the false localized block had wrecked HT/2H; localize=False fixes it.
- West Seneca (trunc-end): END **59:22 (−332s)** → **64:50 (−5s)** (pinned to file end).
- Residual per-game misses (05.09 END −853s, 06.06 2H −31s) are pre-existing detection issues, not
  the truncation logic.

**Wiring (landed):** `game_start_task` overloads the 00:00 "Yes" ("Already started" label +
truncation-framed question) -> `phase_game_start.resolve_truncated_start`: trim at 0 + re-run
`detect_phases(truncated_start=True)` + persist + best-effort TTT re-push. The re-run recomputes
signals (~min); a follow-up can cache the phase_detect-step signals for an instant re-fuse.
**Still to do:** a "still playing" END-task tap for `truncated_end`, and a truncated toggle in the T2
app for the confident-but-truncated games that never get the walk (05.09 / 06.06-Fairport).

---

## EXP-STITCH-01: class-agnostic seam echo — grey fails, chroma works, automation does not yet (2026-08-19)

**Goal (Mark):** an operator "Auto" button measuring the stitch misregistration
from *whatever* is at the seam — person, car, chair, field marking — with no
detector for any object class.

**Instrument validated first.** Synthetic `a`=0.5, `d`=18 injected into real
grass from the GT frames is recovered at the correct lag in 6/6 bands, 0.23–0.57
vs clean-control 0.03–0.09.

**Grey-level echo — negative, fails its null:**
- GT frame 1104 (ball at x=3846 visibly doubled, required 17–19 px): full-height
  band×lag map at the seam statistically identical to ±400 controls (0.03–0.06,
  scattered lags). A tight window **on the doubled ball** reads 0.029–0.058 vs
  controls 0.049–0.076.
- Motion-isolated (temporal-median) variants: seam z = +0.04 vs controls.
  Blob-restricted ACF gives a systematic lag 9–11 everywhere — it measures blob
  **width**.
- 40 archived frames, many placements: seam median +0.050/p90 +0.095 vs control
  median +0.039/p90 +0.074 → **seam ÷ control p90 = 0.68**. The one 10× outlier
  is **two players standing 16 px apart**, confirmed by eye.

**Chroma — positive.** Excluding L (mown grass is a luminance texture), target
vs grass separates **9.7–13.3×**, and vs worst foreground grass **6.6–8.7×**
(with L: 3.9× and 1.35×). Frame 1104's chroma profile shows two lobes, ~45 at
−14 px and ~33 at +3 px with a dip between → separation ~17 px, ratio ~0.45.
Two-copy fit on those rows: **d = 18.0, gain 1.99**, against gain 1.14/1.19 for
frames 1088/1120 and 1.06–1.12 for four control corridors. `a` is predicted from
geometry (`a_pred` = 0.086 for the 1088 ball), making those refusals geometric.

**Automation — not yet reliable.** Chroma ranking prefers a walking person over
the ball on frame 1104; its bands vote 21–35 px, several pinned at the `D_MAX`
grid edge, and a loose gate published the median **25.5 px against 17–19**. The
disagreement is physical — the mesh nulls the ground plane, so disparity scales
with height, and a walking figure disagrees with itself.

**Shipped:** `vpe/seam_echo.py` + `POST /stitch/auto`, proposing or refusing,
never applying; null baked into `measure()` (0/325 control candidates accepted
vs 12–18 at the seam on the same archive frames); chroma reported per candidate.
Every hand-verified case refuses and says what would fix it: a flat single-height
target. Full write-up: `reolink-duo3-tweaks/docs/STITCH_CALIBRATION.md` §15.


---

## EXP-STITCH-02: seam echo withdrawn at scale - it measures a step edge (2026-08-19)

**What was tested:** the shipped `vpe/seam_echo.py` (chromatic candidate selection + two-copy fit on
the Lab-chroma profile, `a` predicted from geometry), run unmodified over the archive.

**Acceptance tests - failed:**

| frame | required | reported |
|---|---|---|
| 1104 (+6 px, real 18 px ghost) | 17-19 px | **33.0 px, published** |
| 1088 (+106 px) | ~0 / refuse | void |
| 1120 (-51 px) | ~0 / refuse | void |

**Null at scale** - 7,688 frames, 46,088 seam candidates, 90,609 controls, 28 games: seam acceptance
7.4% vs control 6.3% (**1.18x**, against the module's own `NULL_MARGIN` of 3.0). `ctl-1200` accepts
more often than the seam. d-histogram overlap 0.85; seam/control median d 31/30 px, unchanged after
matching on colour decile and row band. 96 gate settings swept, none both quiet off-seam and correct
on it.

**Mechanism:** a step edge (shirt against grass) is fitted better by two lobes than by one, so `gain`
rises on precisely the objects the chromatic gate finds best - `gain` is anti-correlated with truth
here. On f1104 all three accepted candidates were a walking player's torso/shorts/leg 37-47 px from
the seam; the ball's band ranked 15th chromatically and `max_fits=10` never fitted it. Forced onto
the ball, the fit returns d=1.

**Agreement inverts and cannot be the criterion:** within-track IQR median 1.0 px / 74% <=1 px at
*controls* vs 2.0 px / 38% at the seam. The steadiest landmark in the corpus is a control reading
d=35.0 px with IQR 0.0 over 25 looks, where truth is 0.

**Own-code flaw worth keeping:** the null guard `if ctl_ok and seam_rate < NULL_MARGIN * ctl_rate`
is skipped entirely when the controls accept nothing, which is common on a single frame - inert at
exactly the sample size the button uses, and the reason single-frame and scale runs disagreed. A null
a small sample can switch off is not a null.

**Outcome:** `/stitch/auto` is diagnostics only. `measure()` always returns `verdict="withdrawn"`
and `anchors_from_measurement` raises unconditionally; the UI has no adopt control. Colour gating was
necessary but insufficient - a fix must discriminate a **ghost** from a **step**, which is new work
with its own acceptance bar. Shards: `F:/archive/duo3_stitch/harvest/report_shards_dense/` (78
`.npz`). Full write-up: `reolink-duo3-tweaks/docs/STITCH_CALIBRATION.md` section 15.5.
