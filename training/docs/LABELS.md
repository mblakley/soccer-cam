# Labels: where they live and how to use them

The single reference for label storage. Ball labels have one home: `ball_labels.jsonl` beside each
game's video. Do not add another store.

## Every label store

**truth**: tools read it as the answer. **inbox**: a person's answers land there; nothing should
read it as truth until it is merged. **derived**: rebuilt from other data.

| Path | What | Written by | Read by | Status |
|---|---|---|---|---|
| `<game dir>/ball_labels.jsonl` | ball verdicts per frame | `cli/merge_label_sets` (`append_label_rows`) | `data_prep/game_sidecars` and, through it, every consumer | truth |
| `<game dir>/game.json` `game_state` | game phases | `field_edit_v2` (human), `data_prep/phase_detect` (detected), `cli/save_ai_review` (read by an AI from the pictures); `source` says which | `active_play_ranges` | truth where `source` is `human`, else derived |
| `<game dir>/game.json` `field_polygon` | field outline | `field_edit_v2` (sets `field_polygon_source`, `field_polygon_verified`), `cli/add_game` and `cli/save_ai_review` (both not verified) | builders, evals, framer | truth when verified |
| `<game dir>/game.json` truncation fields | cut-off recordings | `data_prep/trunc_flag` | pipeline | derived |
| `D:/training_data/far_label/<set>/labels.json` | one labelling set's ball answers (`/static/far-label.html`; `ball-size.html` draws the size of the ball in `*__hare_size1` sets, `ball-clip.html` asks whether it can be seen moving in `*__hare_clip1` sets) | labelling server, `/api/far-label` | `cli/merge_label_sets`; the exceptions below | inbox |
| `.../far_label/<set>/manifest.json` | the set's frames and numbering | set builders (outside this server), `cli/inject_set_candidates` (adds hints) | server, merge command, older trainers | set bookkeeping |
| `.../far_label/<set>/MERGED.json` | merge receipt | `cli/merge_label_sets --write` | `--status` | record |
| `D:/training_data/far_label_rejected/<set>/`, `far_label_retired/<set>/` | sets taken out of the queue (same layout) | no tool in this repo (moved by hand) | nothing; not merged | inbox, set aside |
| `D:/training_data/viewport_label/<set>/labels.json` | where the broadcast view should look (not ball labels) | labelling server, `/api/viewport-label`; manifests by `cli/build_viewport_label_queue`, `cli/extend_viewport_label_queue` | viewport benchmark | truth |
| `G:/player_label/<set>/labels.json` (`PLAYER_LABEL_DIR`) | same-player and who-has-the-ball answers | labelling server, `/api/player-label` (the set builder is not on `main`) | player-tracking scoring | truth |
| `D:/training_data/ball_pick/<set>/labels.json` (`BALL_PICK_DIR`) | which of two marked spots is the game ball, or what is at one marked spot, answered by swiping on a phone (`/static/ball-pick.html`; the set builder is not on `main`: each manifest item has `images`, `center`, `game_id`, `seg`, `f`, and `a`/`b` with `at` as a fraction of the picture, `xy` in source px and `origin`); `skip` means the ball is not clear in that frame, `other_is_ball` that the other spot is a spare ball. An item with only `a` is answered `ball`, `spare`, `not_ball` or `skip`, keeps the place as `spot`, and `another_ball` means a ball is elsewhere in the picture | labelling server, `/api/ball-pick` | nothing yet; not merged | inbox |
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
| `p` | `[x, y]` in the segment's source pixels. Required for `ball`; on `obscured`, where the person marked the hidden ball. The visible-ball readers use it on `ball` only |
| `src` | who gave the verdict. Required |
| `d_px` | ball diameter in source px |
| `size_source` | `human`: the person drew `d_px`. A `d_px` without it is not read as a drawn size |
| `set` | labelling set the row came from |
| `distractors` | `[[x, y], ...]`: look-alike objects a person marked as not the game ball |
| `copied_from` | the set an answer was copied from, when only the copy supplied the row |
| `added_by` | set whose answer added a position, size or distractors to an earlier verdict |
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

Rows listed in `data_prep/known_wrong_rows.json` are left out unless the caller names their list in
`include_known_wrong=`; a row since corrected in place (`label_fix`) counts again.
A mark its author later says is not on the ball, without saying where the ball is, goes there under
`marked_spot_is_not_the_ball`: `not_visible` would claim more than was judged.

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
   It appends only missing rows, and for a verdict already on file a row that adds what it lacks (a
   position, a drawn size, distractor points), keeping the earlier row's other fields. It backs up
   each game file to `D:/training_data/label_backups/<time>/<game_id>/` first, and writes
   `MERGED.json` in the set folder: row counts, conflicts, refused copies, the game file's sha256
   before and after, the answers' sha256, the date; earlier receipts are kept under `previous`. It
   hashes every file it reads and writes nothing if one changed before the write.
3. The set folder stays where it is.

**Copied answers** (`copied_from`) are numbered by the set they were first given in, not by the set
holding the copy. The merge follows the chain to that answer (same verdict, position, size and
`submitted_at`) and places the row by the original set's numbering. A copy whose original cannot be
found or placed, is another game's, or comes from a never-merged set is listed and not written.
The row carries the original answer's verdict, position, size and distractors. Tools that read a
set folder directly still read copies in that set's numbering.

**Never merged.** `data_prep/never_merge_sets.json` lists sets whose answers are known to be wrong,
each with its date and reason. The merge leaves them out; the dry run and `--status` print them.
It also holds single frames in doubt (`rows`: game, segment, `f`, date, reason); they are printed
and not written, and recorded in the receipt as `held_rows`. Set folders are not edited. Tools that
read a set folder directly do not consult the list.

`--write` exits 0 when everything was written, 3 when it finished but left conflicts, refusals or
refused copies out, and 1 when it failed. Stop label editors before a write.

It never writes a verdict that disagrees with the file's current one from the same source, or two
sets' disagreeing verdicts; both are listed. It refuses a whole set whose frame basis is `other`,
whose game cannot be told, whose answers lack `source` (or a person's answer lacks
`submitted_at`), or that has rows in the game file at other frames. Apart from test sets (below) it
treats every set alike: rows carry no hold-out mark, and an evaluation set is merged like any other.

Any other writer must use `append_label_rows`, which refuses a row without `src`.

## Test sets

A set whose name holds `__test_` or `__oldcam_` was drawn to test with. Its answers are test marks: `held_set_frames`
leaves the whole set out whatever the hold-out says, and any answer copied from one; `merge_label_sets` never
merges either, and `append_label_rows` refuses such a row. Score against them by
reading the set's `labels.json` directly.

**Far-labeler answers may say how well the ball was seen** (`visibility` in the set's `labels.json`:
`barely`, `not_fully_clear`, `clear`; keys 1 to 3). It is optional: absent means
not said, never "clear".

**A drawn ball size** (`size_source: "human"`) also keeps how it was drawn, in the set's `labels.json`: `drag_px`
(screen px dragged, the radius) and `zoom` (screen px per source px). A drag under 6 screen px is a plain click.
Answers saved before these fields existed have neither, and could be drawn from 4 screen px.

**An `out_of_play` answer may name a place** (`x`, `y` in the set's `labels.json`): where the dead ball is, if the
person clicked it. It is optional, `merge_label_sets` does not carry it into `ball_labels.jsonl`, and the frame still
counts as no ball in play. `cli/build_human_crops` does not centre its negative crop on it.

## Holding labels out

**Which held-out games earlier models had already seen (traced from the run records, 2026-12-30).**
The shipped Detector B was trained on Pittsford 05.07 (533 ball boxes) and picked its checkpoint on
Cleveland 05.09, so neither is a clean test of it, and Pittsford 05.07 left the locked test set. The
locked test set is now Lakefront 07.08, West Seneca 05.31 and Fairport 06.06. West Seneca 05.31 and
Fairport 06.06 are clean for the shipped models by the records; earlier unshipped runs used the game.
The shipped small search model was trained on no held-out game, but the scorer shipped beside it was
fitted on Fairport 05.30, a judged game. Before that date these far-labeler answers on held-out games
were loaded by unshipped runs: Pittsford 05.07, Cleveland 05.09, Fairport 06.06 and Sullivan 06.06 (a
July crop store). For West Seneca 05.31 and Fairport 2025.07.22 the game was used in training, and
whether their answers were loaded cannot be shown.

**Which games may be trained on is not an experiment's choice.** `HOLDOUT-POLICY.md` is the rule, and the
private register of game use holds each game's status. `load_holdout` adds every game the register keeps
from training to the experiment's own list, and the readers refuse a game without a line.

**Holding further labels out is the training process's job, not labelling's.** Each experiment keeps its own
list in a committed file and passes it to the reader:

```json
{"sets": ["<set folder name>"], "games": ["<game_id>"], "note": "optional"}
```

Both lists are required; empty is fine. `training/holdouts/` is the place for these files.

- A frame is out if **any** of its rows, superseded ones and other sources included, carries a held
  set, or a held set has an answer on it (checked from the set's folder, since a merge writes no row
  for a verdict already on file). A later relabel under another name cannot let it back in.
- An unknown set or game name stops the run. So does a held set whose frames cannot all be placed
  (no usable bookkeeping, and rows for fewer frames than it has answers): merge it or hold out its
  game.
- Code: `load_holdout(path)`, then `holdout=` on the readers; `held_set_frames` for tools that train
  on a set's own frames.
- Training entry points require `--holdout` and record what they applied:

| Entry point | Where the record goes |
|---|---|
| `train_v4_heatmap` | store `index.json` `summary.holdout`, `<runs>/holdout.json`; refuses an index version built under another list |
| `cli/build_human_crops` | store `index.json` `summary.holdout` |
| `cli/b_candidate_crops` | `crops.json` `holdout` |
| `cli/b_verifier` | `report.json` `holdout`; refuses crops cut under another list; held frames are left out of the label crops, candidates, fixed spots and tiles |
| `cli/candidate_chooser` | `results.json` `provenance.holdout`; games only |

A new training tool that reads labels must do the same. Exclusions already written into code
(name tokens in `train_v4_heatmap`, `--exclude` in `build_human_crops`, the game lists in
`cli/ball_box_measure`) still apply on top of the register; none of them allows a game it protects.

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
- **Known problem: rows written from copies at the wrong frame (not fixed, 2026-12-21).** Earlier
  writes read a copied answer in the copying set's numbering, filing it at a frame nobody judged.
  71 historical cases:

  | State in the game files | Rows |
  |---|---|
  | still wrong: listed in `data_prep/known_wrong_rows.json`, left out by the shared reader | 54 |
  | corrected by the owner since (`label_fix`), position changed | 11 |
  | corrected by the owner since (`label_fix`), verdict changed | 4 |
  | superseded by a later row | 2 |

  The 54 by game: heat 05.31 Spencerport 31, heat 05.27 Chili 18, flash 05.09 Cleveland Force 3,
  heat 05.07 Pittsford 2. None of those frames has an earlier verdict, so they read as unlabelled.
  The file keeps the rows; `label_verdicts(..., include_known_wrong=("copy_read_in_wrong_numbering",))`
  shows them for an audit.
- **Suspect rows, still read (to check on the frames).** heat 06.06 Fairport, segment
  `…075456…` f 2872, 2880, 2888 (the same positions as copies, without their `ts`); flash 05.09
  Cleveland Force, segment `…145111…` f 4778 (same answer two frames on) and the row that
  replaced f 4776 (same position). A review counted eight suspects and named these; the other
  three are not identified.
- **Trainers outside `main` that parse the file themselves** would see merged rows, with no
  hold-out and with the known-wrong rows: `training/data_prep/near_mid_dataset.py` (branch `train/near-mid-band-dataset`) and
  `training/experiments/hare` (branch `experiment/hare`). **Each must move to the shared reader with
  a hold-out list before it trains after a merge.**
- **In-place fixes.** `frame_fix` and `label_fix` are exceptions to append-only. After one, the
  set's original answers disagree with the file and the merge lists them as conflicts.
- **Pinned benchmarks.** Scores pinned to a snapshot sha ([DECISIONS](DECISIONS.md) 2026-07-21)
  are not comparable with a read of the live file under the rules above.
- **Held-out data.** A row does not say its set was for evaluation. See "Holding labels out".
- **Rotated games.** `p` is in the upright frame; see "Rotated games" in `CLAUDE.md`.
