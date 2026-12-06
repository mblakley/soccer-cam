# Truncation requests: design

Status: **design, in review** (2026-12-06). Nothing here is built yet. It assumes the per-game
decode lock (`video_grouper/inference/decode_lock.py`, the game-start decode lock change).

A camera manager can tell Team Tech Tools (TTT) that a recording **started late** ("already
started", `truncated_start`) or **ended early** (`truncated_end`). TTT queues a request; the
install that holds the footage claims it, re-runs phase detection under the flag, saves and pushes
the phases, and reports the request completed. Today the request decodes without the game's lock
and is applied in one pass with no record of how far it got. This design makes each step
restartable and makes it impossible for an older answer to overwrite a newer one.

## What is held, and by whom

| Thing | Where | Holder | Released when |
|---|---|---|---|
| **Claim** | TTT | this install | a terminal report (`completed`, `failed`, `cancelled`) is acknowledged |
| **Tracking** | poller, in memory, rebuilt from receipts at start | the poller | the claim is released |
| **Receipt** | `<recording>/restart_request.json`, one entry per request | the request handler | never deleted; it ends in a terminal state |
| **Decode lock** | process memory, per game | the handler, then its workers | the handler let go and no save, push or decode thread started under it is running |
| **Phases** | `state.json` `game_phases`, with a `revision` counter | whoever last saved | n/a |

A receipt holds `{state, kind, waiting_since, base_revision, prev_trim, target, error}`. Every
write to it is atomic (a temp file then a replace) and strict. A receipt that cannot be read stops
the request and is reported; it is never treated as absent, so a later write cannot replace the
whole file. A receipt write that fails stops the request at the state it last recorded: nothing
after it runs, and nothing is reported. `match_info.ini` is written the same way (atomic), so a stop
mid-write cannot leave a partial file.

## States

```
claimed -> trimmed -> decoded -> saved -> pushed -> reported
    \__________ cancelling / expired / superseded / failed _____/   (each -> reported)
```

1. **claimed.** The poller hands the request to the handler and tracks it from now on, so it is
   offered again every poll interval whatever the work counter says (the stranding gap today:
   with an unchanged counter and unchanged footage a claimed request is never listed again).
2. **trimmed** (`truncated_start` only). The receipt records `prev_trim` *before* the trim is
   set, so a cancel can restore it.
3. **decoded.** The handler takes the game's lock. If it is busy, the request stays `claimed`;
   the next offer tries again, and the *first* time it finds the lock busy it records
   `waiting_since`. Under the lock it reads `state.json` (strict) and records `base_revision`.
   It decodes under the stored flags plus its own, and records `target`.
4. **saved.** Under the same hold, a compare-and-set save: if `game_phases.revision` still equals
   `base_revision`, write `target` with `revision + 1`. Otherwise it is **superseded**.
5. **pushed.** The TTT phase update must return success. A `False` result or an exception leaves
   the receipt at `saved`, and the next offer pushes again. The save and the push both run as work
   under the hold (`run_holding` / `finish_holding`), so a cancelled handler keeps the lock until
   they end.
6. **reported.** `completed` is sent only from `pushed`. Writing `reported` to the receipt comes
   after TTT acknowledges.

## Failure cases

- **A crash or stop at any step.** On the next offer the handler resumes from the receipt's
  state. `decoded` resumes at the compare-and-set (no second decode). `saved` resumes at the push,
  `pushed` at the report. A stop before `decoded` decodes again; that is the only repeated work.
- **A lost report response.** The receipt stays one step short of `reported` and the poller keeps
  tracking the request. The report is sent again until it is acknowledged; TTT accepts a repeated
  terminal report as a no-op.
- **A superseding correction.** Another request, or an NTFY answer, saved after `base_revision`.
  The older request never writes: it ends `superseded`, which is reported as failed ("a later
  correction replaced this one"). Its flag is not lost if the newer save carried it, because
  every detector save keeps stored flags (and marks any it did not run under as pending).
- **A cancel mid-write.** TTT's cancel is honoured at every step boundary up to the
  compare-and-set. The handler checks it after taking the lock and again after the strict state
  read, immediately before the save. A cancel seen at any of these points is written to the receipt
  as `cancelling` first; that state is terminal, so a lock that frees later, or a retry, never
  applies the request. Then `truncated_start` restores `prev_trim` (also when the cancel was seen
  during the decode), and the cancel is reported. Once the save happened the request completes:
  the phases are already the correction.
- **Expiry while the lock is busy.** A request that finds the lock busy for longer than the wait
  limit (two hours, from the receipt's `waiting_since`, so a restart does not start a new wait) is
  marked `expired` in the receipt *before* it is
  reported. A lock that frees later does not apply an expired request: `expired` is terminal, and
  only its report is retried.
- **The handler cancelled while a save or push is in flight.** The lock is held by that work until
  it ends, so a later correction cannot be overtaken by it.
- **The event loop closes with a job queued.** A decode job that never started does not keep the
  game locked: once its loop has closed, the next caller takes the lock over, and the job does not
  run if it starts after that. The receipt stays at `claimed`, so the next process redoes it.
- **No final status.** Every exit path, including a missing person model, a decode that raised
  before any status, or the handler cancelled while its worker runs, writes where the run ran
  (or that it did not run). That happens after the worker ends, from the worker's own `finally`.
  The CPU fallback alert goes through the same bounded sender as the pipeline steps. A send that
  returns `False` is retried on the next offer.
- **The answer the NTFY path could not run.** An NTFY answer that finds the lock busy is saved as
  pending (already built). A TTT request for the same recording runs under the pending flag and
  clears it.

## Not covered

- **Two copies of the app on the same recordings.** The lock is per process, and that setup is
  not supported.
- **A wrong TTT acknowledgement**, for example a report that TTT drops after acknowledging it. The
  receipt then reads `reported` while TTT still shows the request as claimed; the next claim
  listing finds the request and re-reports it.
