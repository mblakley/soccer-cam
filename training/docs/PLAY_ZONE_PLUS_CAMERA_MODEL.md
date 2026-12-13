# Play zone plus the camera model (branch `exp/play-zone-plus-camera-model`)

Built on Gemini's `exp/play-zone-anchor` (`243738c6`). Every change is a setting that is off
by default, so this branch with no `--config` runs exactly as `exp/play-zone-anchor` does, and
with `training/configs/framer/play_zone_anchor_optics.json` it runs Gemini's best setup.

Nothing here has been run on footage. The scores below are rules written before any run, not
results.

## The changes

| # | Change | Setting (off value) | Arm config |
|---|---|---|---|
| 0 | Gemini's best settings saved as named configs | `play_zone_anchor_pz2.json`, `play_zone_anchor_optics.json` | (the locked comparator) |
| 1 | Angles from the camera model, and distances on the sphere | `track.angle_lens` (`[]`), `track.great_circle` (`false`) | `arms/a1_great_circle.json` |
| 2 | Coast a lost ball on its last velocity (EXP-COAST-01's design) | `track.coast_s` (`0`) | `arms/a2_coast.json` |
| 3 | Play-zone exceptions for balls in the air and in the goal areas | `track.play_exempt_above_field` (`false`), `track.play_exempt_goal_m` (`0`) | `arms/a3_zone_exceptions.json` |
| 4 | Zoom from the camera model's ball size | `path.zoom_size_source` (`"flat"`) + `--camera-calibration` | `arms/a4_camera_zoom.json` |

Each arm file is the optics config plus that one change.

### 1. Camera-model angles (`angle_lens`, `great_circle`)

`angle_lens` takes a 14-number `camera_model.Lens` vector and links rows by each row's ray in
that lens (per-half field of view, distortion, seam rotation), in the camera frame, so it needs
no pose or scale. The camera path keeps the renderer's ideal angles.

**What this does today: nothing.** DECISIONS 2026-12-10 (f) adopted the ideal panorama as the
camera model ("Fitted distortion is not adopted"), and no fitted lens is stored in the repo.
The ideal lens gives exactly Gemini's `pixel_to_yaw_pitch` angles; a unit test checks the angles
and the track match bit for bit. `angle_lens` becomes a test arm only once a fitted lens wins on
held-out lines.

What can be tested now is `great_circle`: link, restart and play-zone distances measured as the
angle between rays, so a yaw step counts for less away from the horizon (by cos(pitch)). The
effect is small near the horizon and largest for balls high in the frame.

### 2. Coast (`coast_s`, with `coast_fit_s`, `coast_min_rows`, `coast_conf`)

After a gap no link bridges, carry the ball on at the slope of its last 1 s of tracked
positions for up to `coast_s`, at confidence 0.3, inside the image. Ported unchanged from
`exp/coast-on-velocity` with its two tests. Source pixels are linear in the ideal panorama's
angles, so this is a coast on the last angular velocity. `diagnostics.json` gains
`coasted_frames`.

### 3. Play-zone exceptions

- `play_exempt_above_field`: a row above the field outline's far edge pays no play-zone cost.
- `play_exempt_goal_m` (and `play_exempt_goal_half_width_m`, default 20 m): a row inside the
  field within this distance of either goal line and near the long axis pays no play-zone cost.

There is no keeper-hold detector, so the goal-area region stands in for "a few seconds after the
keeper holds it". Goal-area membership reads the camera model when `--camera-calibration` is
given and the flat geometry otherwise. On a synthetic field the flat geometry put a far-corner
decoy at (91, 48 m) instead of (95, 58 m), inside the band, which let the decoy back in. **Run
this arm with a calibration, or expect corner decoys.** `diagnostics.json` gains
`zone_exempt_rows_span`.

A risk to watch: the outline's far edge is a chord between polygon points while the true far
line curves up in the panorama, so a ball on the far touchline between vertices can sit just
above the outline and count as "in the air".

### 4. Camera-model zoom (`zoom_size_source = "camera_model"`)

The ball's expected size, and so the zoom (the lens table or `view_width_m`'s formula), comes
from the calibrated camera model: the apparent size of a ball resting at the row's ground point
under the game's pose. Needs `--camera-calibration <report.json>` with a `pose_ideal` for the
game. The pose's scale is not certified (DECISIONS 2026-12-11 (b)); a wrong height or field size
scales this zoom by the same factor.

**Blocker:** the calibration reports cover Fairport 05.30, WNY Flash 05.30, Lakefront 06.06,
RNYFC 05.01, Chili 06.20, NY Rush 05.10 and Fairport 05.28 (DECISIONS (f)). None is p01's,
p02's or p03's game. Calibrate those games (`training/cli/camera_calibration.py`) before arms 3
(with the camera model) and 4 can run on them.

## Test protocol

1. **Lock.** Run `play_zone_anchor_optics.json` unchanged (`--arm hybrid`) on p01 to p03. It must
   reproduce EXP-OPTICS-01 within 1 frame per clip (92/92, 82/87, 63/67). If it does not, stop:
   the settings or the rows differ from Gemini's run, and nothing below means anything.
2. **Held-out clip.** Pick at least one labelled clip nobody tuned on. p02 is not clean (the
   PLAYZONE-02 round was designed after watching it). If p04 to p08 are not labelled yet,
   labelling one comes first. fresh1 (Fairport 05.28) can be reported but its person rows lack
   far-side tiles, so the play zone does not fire there the same way.
3. **One change at a time.** Score each arm alone against the locked run, on p01 to p03 plus the
   held-out clip. No arm is tuned after its first run; a changed setting is a new declared arm.
4. **Guards, every arm, every clip** (the current limits): `max_blank <= 0.05`; `tilt_pass`;
   no path solve falling back to uncapped; `hfov_p50 <= locked + 2.0°`; pan reversals not up by
   more than 2 per minute on any clip.
5. **Noise.** At 96 to 98% in frame, 1 or 2 frames per clip is within noise, so a pass needs the
   held-out clip, not only the pooled number.

## Pass rules (written before any run)

- **Arm 1, `great_circle`:** passes if the held-out clip's `ball_any` is not lower than locked,
  pooled p01 to p03 is not lower by more than 1 frame, and the guards hold. It is a correctness
  change, so neutral counts as a pass.
- **Arm 2, coast:** passes if lost seconds summed over p01 to p03 and the held-out clip fall by
  at least 10% against locked, the longest loss is not longer on any clip, the held-out clip's
  `ball_any` is not lower, and the guards hold.
- **Arm 3, zone exceptions (with calibration):** scored first on the frames whose truth is at or
  outside the field outline or inside a goal area (as the design's E3). Passes if those frames
  gain at least 2 in frame pooled, no clip loses more than 1 frame overall, jumps of more than
  60° yaw in under 1 s do not increase, and the guards hold.
- **Arm 4, camera zoom:** passes if pooled `ball_any` is not lower by more than 1 frame, the
  held-out clip is not lower, p02's field-of-view spread (p90 minus p10, locked 24.1° to 64.9°)
  narrows, and the guards hold.

A pass adopts nothing by itself: passing arms are combined in one more declared run, then judged
by eye on the rendered clips.

## Tested on this branch

Unit tests (no footage): `tests/test_clip_framer.py`, `tests/test_camera_model.py`,
`tests/test_ray_track.py`. A synthetic 60 s field (ideal camera, one ball, a corner decoy,
16 players) ran `plan_clip` with each arm and with all of them, with the renderer's blank-area
bound stubbed out because the renderer was not installed. That run is how the goal-area problem
in change 3 was found. It says nothing about real footage.
