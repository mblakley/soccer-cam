# Local ball-track replay

Use this tool to correct one short window of a saved Homegrown ball track. It runs locally on cached ball candidates and explicit reviewed clicks. The normal Homegrown selector and renderer keep their existing entry points.

## Inputs

- Detector observations in candidates/2 format from the service or b_person_rows/1 from the legacy archive. Candidates are interpreted in original panorama pixels. The service cache may include both raw B and Near candidates and routed candidates. The tool prefers the raw rows when present.
- A baseline sampled track with frames, ball_xy and confidence in original source pixels. Its frame indices use the same global axis as the labels. For service candidates, supply --native-track if the baseline was generated without stabilization and has no coordinate-space marker. With Standard stabilization, clip-framer-track.json is in planning coordinates and must first be mapped back through its source-bound motion artifact. Supply --candidate-offset if service candidate keys are relative to a trimmed video.
- A global-frame far-ball label export with human tags. Pass each reviewed visible click to --anchor. Optionally supply --distractor-frame for frames with coordinate-based distractor marks, and --check for independent visible position labels. The solver reads position labels only for the explicitly requested corrections.
- A source clock with frames containing g and pts and a time_base pair. This is the timing shape used by the service score clock. An off-grid click requires its own exact source frame and timestamp. Use --fps for an archive replay when only nominal cadence is available.
- Optional --rescan input in candidates/2 format with original-pixel rows on the global frame axis. Use this for a locally rerun detector, for example at native cadence or on an enlarged far-side crop. Its dimensions must match the primary evidence.

## Run

```powershell
python -m training.cli.ball_track_replay --candidates $candidates --track $baseline --labels $labels --clock $clock --anchor $first --anchor $last --check $heldOut --output $repaired
```

Supply further --anchor arguments to subdivide the window. The output file must be new. The command copies the baseline samples outside the outer clicks and replaces the samples between them. It writes a compatible sampled track with a replay receipt that records input digests, timing, per-sample evidence, and position errors on any held-out checks.

## Interpreting the replay

The click positions are exact constraints. Between each adjacent pair, the current framer finds a connected path through detector candidates near the time-interpolated source-pixel corridor. It weights detections by how close they lie to that corridor. The default corridor radius is 25 source pixels and the maximum duration of a link is 0.65 seconds. These are starting settings for short local repairs. A rapidly changing pass or airborne trajectory may need another ball click or a different corridor.

Samples without linked detector evidence have a null position. A disconnected window can still contain exact human clicks. A selected measured sample can come from a cached detection or a supplied rescan. The receipt distinguishes those cases from human pins and unresolved frames. It cannot establish that the selected position is the ball on a frame without independent confirmation. Use checks withheld from repair, and use contiguous labels if evaluating true continuity.

Ball clicks remain valid location evidence during dead ball, including while a player is preparing a throw-in. Supply stop and restart intervals through the separate match-state workflow. Replay receives only location and distractor annotations. For a span that includes a stoppage, make separate replay windows on the two sides to keep the selected path from linking across the restart.

If no candidate is available near the clicks, run targeted native detection or ask for an extra reviewed frame. A later reviewed anchor can narrow the corridor without changing the underlying detector. Preserve the prior output so its digest can be matched to the receipt.
