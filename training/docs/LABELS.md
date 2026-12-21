# Labels: where they live and how to use them

The single reference for label storage. Ball labels have one home: `ball_labels.jsonl` beside each
game's video. Do not add another store.

## Every label store

**truth**: tools read it as the answer. **inbox**: a person's answers land there; nothing should
read it as truth until it is merged. **derived**: rebuilt from other data.

| Path | What | Written by | Read by | Status |
|---|---|---|---|---|
| `<game dir>/ball_labels.jsonl` | ball verdicts per frame | `cli/merge_label_sets` (`append_label_rows`) | `data_prep/game_sidecars` and, through it, every consumer | truth |
| `<game dir>/game.json` `game_state` | game phases | `field_edit_v2` (human), `data_prep/phase_detect` (detected; `source` says which) | `active_play_ranges` | truth where `source` is `human`, else derived |
| `<game dir>/game.json` `field_polygon` | field outline | `field_edit_v2` (sets `field_polygon_source`, `field_polygon_verified`) | builders, evals, framer | truth when verified |
| `<game dir>/game.json` truncation fields | cut-off recordings | `data_prep/trunc_flag` | pipeline | derived |
| `D:/training_data/far_label/<set>/labels.json` | one labelling set's ball answers | labelling server, `/api/far-label` | `cli/merge_label_sets`; the exceptions below | inbox |
| `.../far_label/<set>/manifest.json` | the set's frames and numbering | set builders (outside this server), `cli/inject_set_candidates` (adds hints) | server, merge command, older trainers | set bookkeeping |
| `.../far_label/<set>/MERGED.json` | merge receipt | `cli/merge_label_sets --write` | `--status` | record |
| `D:/training_data/far_label_rejected/<set>/`, `far_label_retired/<set>/` | sets taken out of the queue (same layout) | no tool in this repo (moved by hand) | nothing; not merged | inbox, set aside |
| `D:/training_data/viewport_label/<set>/labels.json` | where the broadcast view should look (not ball labels) | labelling server, `/api/viewport-label`; manifests by `cli/build_viewport_label_queue`, `cli/extend_viewport_label_queue` | viewport benchmark | truth |
| `G:/player_label/<set>/labels.json` (`PLAYER_LABEL_DIR`) | same-player and who-has-the-ball answers | labelling server, `/api/player-label` (the set builder is not on `main`) | player-tracking scoring | truth |
| `D:/training_data/v4_fields/<game>/polygon.json` and its `canonical_paths` | field outline, warp pipeline | labelling server, `/api/field-boundary` | warp and field mask | truth |
| `D:/training_data/games/<game>/` manifest database | older field outlines and phases | labelling server, `/api/field-boundary`, `/api/game-phases` | the same editors | legacy |
| `D:/training_data/review_packets/<id>/annotation_results.json` | review-packet and gap answers | labelling server, `/api/packets`, `/api/gap-reviews` | packet ingestion | inbox, legacy |
| `.../review_packets/ball_verify/verification_results.json`, `tracking_lab/feedback.json` | candidate verdicts, tile feedback | labelling server | tracking lab, threshold sweep | legacy |
| `<recording>/field_polygon.json`, `phases.json` | the product pipeline's detections | `video_grouper/pipeline/steps` | pipeline steps | derived |

## `ball_labels.jsonl` rows

Append-only, one JSON object per line. The first line is a header:
`{"_meta": {"schema": "ball_labels/1", "game_id": ..., "units": "source_px", "coord": "p=[x,y]", "actions": [...]}}`.

| Field | Meaning |
|---|---|
| `seg` | segment file name without extension (`game.json` `segments[].seg`) |
| `f` | 0-based frame within the segment; global frame = `global_offset` + `f` |
| `a` | `ball`, `not_visible`, `out_of_play`, `obscured` (hidden, for example behind a player) |
| `p` | `[x, y]` in the segment's source pixels. Required for `ball`. A few non-ball rows keep a position; readers ignore it |
| `src` | who gave the verdict. Required |
| `d_px` | ball diameter in source px |
| `size_source` | `human`: the person drew `d_px`. A `d_px` without it is not read as a drawn size |
| `set` | labelling set the row came from |
| `ts` | when answered. ISO 8601 text in new rows; older rows hold integer epoch seconds; `null` where no one submitted it |
| `frame_fix` | the row was moved to the judged frame: `from`, `offset`, `reason`, `date` |
| `label_fix` | the verdict was corrected in place: `on`, `from`, `basis`, sometimes `submitted_at` |
| `reviewer`, `hint`, `hint_p` | on some rows: who reviewed, and the machine hint they saw |

`src` values:
- `human`: a person's answer, including a hint the person accepted or corrected. The only value the
  shared reader returns by default, and the only one the labelling page sends.
- any other value: machine-generated, labels from a reference model. A caller gets these only by
  naming the value in `sources=`.

A set's answer carries the same thing in its `source` field, and the merge copies it into `src`.
An answer without `source` is not a person's, with one proven exception listed in
`UNSOURCED_HUMAN_SETS` (`irondequoit`, answered before the field existed: every answer is stamped
`submitted_at` by the server, and many are a shown hint the person accepted). Machine pre-seeded
answers have no `submitted_at` and stay excluded.

## Reading

Use `training/data_prep/game_sidecars.py`. Never parse the file yourself
(`tests/test_label_store_guard.py` fails if a new file does).

- `label_verdicts(path, sources=("human",))`: `{(seg, f): row}`.
- `load_human_labels(path, seg_offsets(segments), ranges=None)`: `(balls, not_visible)` by global
  frame. `not_visible` holds `not_visible` and `out_of_play`; `obscured` frames are in neither.
- `load_human_ball_sizes(path, offsets)`: drawn diameters.

Rules: only the named sources count (people by default); among those, **the last row of a frame in
the file wins**, so a later "not visible" removes an earlier ball. To drop warm-up, halftime and
post-game, pass `ranges=active_play_ranges(segments, game_state)`; it returns `[]` when a game has
no phases, so check before passing it (`[]` keeps nothing).

## Writing, and the life of a labelling set

1. Answers land in `far_label/<set>/labels.json`. This is an inbox.
2. Merge them into the game files:
   ```bash
   python -m training.cli.merge_label_sets --all            # dry run
   python -m training.cli.merge_label_sets --set NAME --write
   python -m training.cli.merge_label_sets --status         # no receipt, newer answers, conflicts
   ```
   It appends only missing rows (or a drawn size the file lacks for the same verdict), backs up each
   game file to `D:/training_data/label_backups/<time>/<game_id>/` first, and writes `MERGED.json`
   in the set folder: row counts, conflicts, the game file's sha256 before and after, the answers'
   sha256, the date; earlier receipts are kept under `previous`.
3. The set folder stays where it is.

**Never merged.** `data_prep/never_merge_sets.json` lists sets whose answers are known to be wrong,
each with its date and reason. The merge leaves them out; the dry run and `--status` print them.
Their folders are not edited. Tools that read a set folder directly do not consult the list.

It never writes a verdict that disagrees with the file's current one from the same source, or two
sets' disagreeing verdicts; both are listed. It refuses a whole set whose frame basis is `other`,
whose game cannot be told, whose answers lack `source` (or a person's answer lacks
`submitted_at`), or that has rows in the game file at other frames. It treats every set alike:
rows carry no hold-out mark, and an evaluation set is merged like any other.

Any other writer must use `append_label_rows`, which refuses a row without `src`.

## Holding labels out

**Holding labels out is the training process's job, not labelling's.** Each experiment keeps its own
list in a committed file and passes it to the reader:

```json
{"sets": ["<set folder name>"], "games": ["<game_id>"], "note": "optional"}
```

Both lists are required; empty is fine. `training/holdouts/` is the place for these files.

- A frame is out if **any** of its rows, superseded ones and other sources included, carries a held
  set, or a held set has an answer on it (checked from the set's folder, since a merge writes no row
  for a verdict already on file). A later relabel under another name cannot let it back in.
- An unknown set or game name stops the run. So does a held set whose frames cannot be placed (no
  rows and no usable bookkeeping) when reading a game file.
- Code: `load_holdout(path)`, then `holdout=` on the readers; `held_set_frames` for tools that train
  on a set's own frames.
- Training entry points require `--holdout` and record what they applied:

| Entry point | Where the record goes |
|---|---|
| `train_v4_heatmap` | store `index.json` `summary.holdout`, `<runs>/holdout.json` |
| `cli/build_human_crops` | store `index.json` `summary.holdout` |
| `cli/b_candidate_crops` | `crops.json` `holdout` |
| `cli/b_verifier` | `report.json` `holdout`; refuses crops cut under another list |
| `cli/candidate_chooser` | `results.json` `provenance.holdout`; games only |

A new training tool that reads labels must do the same. Exclusions already written into code
(name tokens in `train_v4_heatmap`, `--exclude` in `build_human_crops`, the game lists in
`cli/ball_box_measure` and `cli/candidate_chooser`) still apply on top.

## Exceptions: tools that still read a set's answers

These score or train on a set's own clip and frame numbering, which the game file does not use.
They read a person's answers only, through `read_set_answers` / `set_ball_positions`:
`train_v4_heatmap`, `cli/build_human_crops`, `world_model/clip_eval`,
`cli/far_upscale_measure --far-set`.

**Excluded 2026-12-21:** `train_v4_heatmap` no longer builds a crop store from labelling sets
(it refuses). Sets written since it was made name no clip, or name a game folder where it needs
one video file, and it applies one game's field polygon to almost every set. It still trains from
a store that already has an `index.json`.

## Traps

- **Frame alignment.** A set's `frame_idx` means what its manifest says: a segment clip's frame, the
  game's global frame, or something else (a trimmed or extracted recording). Never find the frame by
  seeking in video and comparing; that wrote rows one or two frames late
  ([DECISIONS](DECISIONS.md) 2026-06-26, 2026-12-09 (e)).
- **Late rows.** Those rows were moved in place and carry `frame_fix` (Irondequoit 06.15: see the
  known problem below). Anything built from the files before 2026-12-09 read the late rows.
- **Known problem: Irondequoit 06.15 (not fixed).** Rows from `heat_0615_gaps1` and
  `heat_0615_normlowconf1` look 8 to 25 frames late on their images (review, 2026-12-21).
  [DECISIONS](DECISIONS.md) 2026-12-09 (e) says this game's sets were held, yet the file shows
  `frame_fix` offset -1 on them (as on `heat_0615_lowconf_visible` and `iron_ourloss_spans`). Do not
  train or score on these positions until they are re-checked. The data is unchanged.
- **Trainers outside `main` that parse the file themselves** would see merged rows, with no
  hold-out: `training/data_prep/near_mid_dataset.py` (branch `train/near-mid-band-dataset`) and
  `training/experiments/hare` (branch `experiment/hare`). **Each must move to the shared reader with
  a hold-out list before it trains after a merge.**
- **In-place fixes.** `frame_fix` and `label_fix` are exceptions to append-only. After one, the
  set's original answers disagree with the file and the merge lists them as conflicts.
- **Pinned benchmarks.** Scores pinned to a snapshot sha ([DECISIONS](DECISIONS.md) 2026-07-21)
  are not comparable with a read of the live file under the rules above.
- **Held-out data.** A row does not say its set was for evaluation. See "Holding labels out".
- **Rotated games.** `p` is in the upright frame; see "Rotated games" in `CLAUDE.md`.
