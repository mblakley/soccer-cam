# Working on the hare

The hare is the small model that finds the ball in a crop of the panorama. This page is the whole
improvement loop. Every step is a command in this folder, run from a clean checkout. If a step needs
something that is not written here, add it here first. `PLAN.md` holds the design and its history,
`FILM_CPU.md` the full film run, `training/docs/LABELS.md` the label rules.

## Goal

Automatically make a soccer video a parent or coach would enjoy, with no camera operator. The ball
tracker is one part of that: it helps the camera follow play, copes with not knowing, and recovers
gracefully.

| Measure | Required | Ideal |
|---|---|---|
| Visible game ball in the picture, on a game never used for development | at least 90% | at least 99% |
| Finding the ball, on the same human-marked frames | as often right as the reference detector, or more | |
| 90 minutes of a new game on a laptop CPU, nothing cached | 8 h or less | under 4 h |
| Camera moves to the wrong object | as few as possible | none |
| Recovery after losing play | measured | not noticeable |
| Camera motion | stable and purposeful | natural |

- Ball and player detection both stay in the product, because who touches the ball matters. They
  share one clock, and an unknown ball position stays unknown.
- Any PC makes the same decisions from the same video, using committed code.

Set 2026-12-22; the ball-finding bar was added 2026-12-23. Change it here, not in a chat.

## Rules

- Commit before a run that counts, and pass `--require-clean`. The result file then records the
  revision, arguments and package versions. Never score with a script that is not committed.
- Never copy code to another machine by hand. Use a Git checkout there, or run here and read the
  videos over the network.
- A long run needs an unchanged checkout. Give it one of its own, and keep editing in yours:
  `git worktree add --detach ..\soccer-cam-hare-run <commit>`, then `uv sync` there.
- The games in `training/holdouts/hare.json` are for scoring only. `review_picks` and `build_clips`
  refuse them. A final-check game is refused by `field_score` too.
- A person's marks decide what is right. The reference detector is the bar to beat, not the truth.
- Pictures and result files show players and private paths. Keep them outside the repository.
- Write what was measured in `training/docs/EXPERIMENTS.md`, in the same commit as the change.

## Setup

```powershell
uv sync              # scoring, films and pictures
uv sync --extra ml   # adds PyTorch, for training and for score.py
```

Run everything in one PowerShell window. Sign in to the GPU server's shares first, and keep the window
open: closing it signs out. Never rely on a share that already opens, because another program's
sign-in ends when that program does (on 2026-12-23 that stopped five runs partway).

```powershell
$server = '<GPU server>'
$cred   = Import-Clixml '<saved credential for the server>'
foreach ($share in 'video', 'training') {
    New-PSDrive -Name "hare-$share" -PSProvider FileSystem -Root "\\$server\$share" `
        -Credential $cred -ErrorAction Stop
}
# the game registry and build specs name videos as F:\..., the server's own drive letter
New-PSDrive -Name F -PSProvider FileSystem -Root "\\$server\video" -Credential $cred -Persist `
    -ErrorAction Stop
```

End with `Remove-PSDrive F`.

The commands below use these:

```powershell
$game     = "\\$server\video\<team folder>\<game folder>"   # holds game.json and the marks
$run      = '<folder with manifest.json and hare.onnx>'
$work     = '<a private folder outside the checkout>'
$heldArgs = '--holdout', 'training/holdouts/hare.json',
            '--registry', "\\$server\video\training_data\game_registry.json",
            '--holdout-sets-dir', "\\$server\training\far_label"
```

## One turn on a whole game

The path over a whole practice game is improved one cause at a time. A turn ends the day it starts, and every turn reports
the same numbers: time on the right ball, seconds lost, jumps, hours per game.

1. `run_game_test.ps1 -Release` searches the game, chooses the paths, and leaves `table.json` (beside the released version),
   three films and, per path, `causes-<path>.json`: every stretch off the ball with one cause, the costliest cause first
   (`loss_causes.py`). It also says how much of the play the marks cannot judge.
   Before a change to the path chooser goes further, `run_cases.ps1` runs it on the growing list of test cases: one table
   says for every case whether it is right, and better or worse than the release. The list and the games stay outside
   the repository.
   `run_showcase.ps1` films six stretches of it, good and bad ones chosen by rule, with the released camera above and the new one below.
   `run_cameras_apart.ps1` counts where a new version's camera and the released one point to different places, and draws the pictures for two judges. `apart_answers.py` hands out the moments still to be judged and counts the judges' test and the places; it needs only the lists and the answers.
   `run_alone_rule.ps1` chooses the seconds of the charge for what stays alone and, with them, judges it against the charge beside the field (`alone_rule.py`).
   `run_find_cost.ps1` puts one graded cost for every find in place of that charge: signs and weights first, each game left out in turn, then the paths with the committed weights and the verdict (`find_cost_fit.py`).
   `run_follow_first.ps1` counts from saved finds what a cheaper search would cost and miss: two tiles while the ball is held, the whole field at a signal.
2. `run_loss_sheet.ps1` draws the longest stretches of the top cause, with the ball, the path and all finds. Look at three to five
   before deciding what to change.
3. Write the change and its rule in EXPERIMENTS before running it. A change to the choice of the path runs on the saved
   finds, in minutes. A change to the finder is a training, at night.
4. Record the result, also when it does not help.

Games the hare trained on show the best case. Only a game it never saw proves anything.

## The loop

1. **Score** the current model on the whole field, beside the reference detector.

   ```powershell
   uv run python -m training.experiments.hare.field_score --game-dir $game --run $run `
       --stage $work\stage --out $work\score --require-clean
   ```

   `--game-dir` takes several folders. Each game is written to `score\<game id>.json` as it finishes,
   and the totals to `score\total.json`.

   It scores every marked frame with the ball near the camera and 40 seeded others. Read `first`
   (the best find is the marked ball) for `hare` against `reference`. Compare models with the same
   `--margin`, `--tolerance`, `--far` and `--seed`; the defaults are the standard ones.

   To see the same scores without finds that never move, for both detectors:

   ```powershell
   uv run python -m training.experiments.hare.ignore_still --scores $work\score --out $work\score-still --require-clean
   ```

   Add `--field-only --game-dir $game` (every scored game's folder) to drop finds outside the field
   outline instead, and read `on_field`: marks with the ball on the field.

   To search a whole game at a steady rate and see whether the joined finds stay near the ball:

   ```powershell
   uv run python -m training.experiments.hare.field_path scan --game-dir $game --run $run `
       --stage $work\stage --out $work\scan --require-clean
   uv run python -m training.experiments.hare.field_path path --scans $work\scan --out $work\path.json --require-clean
   ```

2. **Look at what it gets wrong**, on a game it may train on.

   ```powershell
   uv run python -m training.experiments.hare.review_picks wrong --score "$work\score\<game id>.json" `
       --game-dir $game --stage $work\stage --out $work\<game>-wrong @heldArgs
   ```

   This writes numbered sheets, one picture per place, and `places.json`. `*` marks a find that beat
   the ball; `+12` means the same place fired in 12 more frames. A person checks them. Anything that
   could be a spare ball, or that nobody can name, is left out: it is neither a ball nor "not a ball".

   To ask on a phone instead, one picture at a time, make a set for the swipe page. It holds only the
   finds that beat the ball, and the answers go straight into step 4:

   ```powershell
   uv run python -m training.experiments.hare.review_picks ask --score "$work\score\<game id>.json" `
       --game-dir $game --stage $work\stage --out "\\$server\training\ball_pick\<set>" `
       --title '<title>' @heldArgs
   ```

   To ask about the moments where a finished track goes wrong instead (it jumps, or loses the ball for more than
   a second), give it the `out\hare` folder of `run_game_test.ps1`:

   ```powershell
   uv run python -m training.experiments.hare.review_picks moments --track $work\out\hare `
       --game-dir $game --stage $work\stage --out "\\$server\training\ball_pick\<set>" `
       --title '<title>' @heldArgs
   ```

   To ask about new moments near the camera, at a player's feet, where the hare is wrong or unsure, run
   `run_near_feet.ps1` (its first lines say how). It takes the likely place from the reference detector's
   saved finds, never at a moment a person has marked. Look through the finished set, then copy it to
   `\\$server\training\ball_pick\<set>`. The page lists sets by folder name, so the name decides the order.

3. **Ask about doubtful marks** with the swipe page when a stored training window has two candidate
   spots. `rows.json` is a list of `id`, `game_id`, `seg`, `f`, `window`, `marked`, `other` and
   `npz_sha256`, where `id` names the window file in `--data`.

   ```powershell
   uv run python -m training.experiments.hare.review_picks swipe --rows $work\rows.json `
       --data <windows folder> --out "\\$server\training\ball_pick\<set>" --title '<title>' @heldArgs
   ```

   The labelling server picks the set up at once, at `/static/ball-pick.html?set=<set>`. Answers land
   in `labels.json` in the same folder.

4. **Apply answers** through `training/data_prep/game_sidecars.py`, after showing the person who made
   the marks what would change. Skipped frames stay out of training.

   Then write down, per game, what the person decided about the sheets and the doubtful marks:

   ```powershell
   uv run python -m training.experiments.hare.review_picks checked --game-dir $game `
       --places "$work\<game>-wrong\places.json" --except w001 w017 `
       --answers $work\answers.json --out "$work\checked\<game id>.json" @heldArgs
   ```

   The answers given on the swipe page come from one job, `run_swipe_answers.ps1` (its first lines say how). It reads every
   answered set and writes `<game>.answers.json` for `--answers`, new ball places as `<game>.balls.jsonl` for `"answers"` in
   `build_clips`' spec, and `doubtful_marks.json`. Copy that file here and commit it: the scores leave those marks out.

   `--except` names every place that could be a ball or that nobody could name. `answers.json` is a
   list of `game_id`, `seg`, `f` and `use`: `leave_out` for a frame that was unclear, `spare` with
   the `xy` of a ball that is not the game ball, `not_ball` with the `xy` of something else, or `unsure`. `--picks <labels.json>` reads the answers to an `ask`
   set: "not a ball" counts unless another ball is in the picture, "spare ball" is taught as neither,
   and "game ball" leaves the frame out, because its mark is somewhere else. Any input may be left out.

   Before a person has answered, an AI assistant may name the items of an `ask` set that are plainly
   not a ball, with nothing else in the picture that could be one:
   `--asked <set>\manifest.json --screened k003 k007`. They are kept apart from a person's answers
   (sample label `screened`, not `checked`), and a person's answer to the same item replaces them.

5. **Build and train**: `build_clips.py`, then `train.py --require-clean` for three seeds. Both
   print their usage with `--help`. Name each game's checked file as `"checked"` in the build spec, so
   that wrong finds go in together with ball examples from the same games. A wrong find is taught only
   inside the picture that was checked, and a spare ball as neither ball nor background. Train the same
   data once more with `--drop-label checked,screened` to see what the wrong finds changed.

   `run_round.ps1` does all of this as one job on a GPU worker: it builds the data, trains three seeds
   with and without the checked wrong finds, and scores each model on the practice games you name. A
   practice game must not be in the build spec. Start it from a Git checkout on that PC, through its
   job queue (`training/docs/FLEET.md`, section 8).

   `field_score.py --strips` searches the same field in a few wide pieces instead of a few hundred crops,
   which is faster. The film does this when it loses the ball with `film_cpu.py --field-search`.

   With `-BallPx 10,6` it compares crop sizes instead: one arm per number, whose crops are shrunk where
   the ball should look larger than that many px, and a `plain` arm at full size. The build spec needs
   `"store": 768`, so the ball can sit anywhere in the widest crop. A model trained this way is searched
   the same way: its size is in its manifest, and `field_score` picks the crops from it.

6. **Score again** with step 1 on the held-out games, then make a film (`FILM_CPU.md`).

7. **Score the film** against a person's marks with `film_score.py`: whether the ball is in the picture,
   which marks count, and why it was missed, including moves to a wrong object. For recovery times give the
   report to `film_review.py`; that needs marks at most 0.65 s apart. `follow_score.py` counts the tracker
   itself: how often it was on the ball, and why not at every other mark. `run_follow.ps1` compares two ways
   of searching for a lost ball on one camera segment, on the 4070 machine.
