# Current Status

## 2027-01-02 — The field outline can be checked and corrected in Team Tech Tools

- After the field is looked for, Soccer-Cam reports its outline and sends one picture of it, put together from 15 moments so
  that players drop out. Camera managers can agree with it or correct it there; both do the same as the page here
  (`docs/FIELD_AND_GAMES.md`, part 2). Processing waits for that only in a team that turned it on, for two hours at most.
- A corrected outline always searches for the ball again, also in a game whose video was made steadier before.

## 2027-01-02 — The field size can come from Team Tech Tools

- A camera manager can give the size of a recording's field there, and Soccer-Cam keeps it and makes the video again as it
  does for its own page (`docs/FIELD_AND_GAMES.md`, part 1). The check-in says whether this install can (`can_set_field_size`).
- A new size no longer searches for the ball again in a game whose video was made steadier before. The detector still checks
  that what it reuses was found with the same video, model and outline.

## 2027-01-01 — A field's size from the recording: in a simulation half of fields within 10% at best

- Length from the near touchline needs both corners to half a degree, and the true lens angle: 1% off is 6 to 7% of the
  length. The detected outline misses near corners by 1 to 8 degrees. Following the painted line found 3 of 5 read by eye.
- Width from the usual shape is within 10% for about 6 in 10 mapped pitches (© OpenStreetMap contributors), even with
  the exact length.
- Not connected to the product. No field has been measured, so there is no accuracy on real recordings and nothing
  confirms the scale. The tool gives one decision and declined all five recordings tried. `FIELD_SIZE_ESTIMATE.md`.

## 2027-01-01 — The tools refuse games that are kept for testing

- Every tool under `training/` that uses a recording's pictures now asks the register of game use first and stops when the game is
  kept for testing, is not registered, or cannot be identified (`HOLDOUT-POLICY.md`, DECISIONS 2027-01-01).
- A computer needs to be told where the register is before these tools run on it: `place.json` in
  `.soccer-cam/game-use` in the user's home folder, with the place and the hash of one line that must be in it. Until then
  they stop. `deploy_worker.ps1` takes both as `-GameUseRegister` and `-GameUseHead`. A computer that cannot reach the
  register can be given a copy; nothing is used from a cache.
- The labelling pages answer 403 for such a game. Marking a set of one needs a `mark` permit for that set, setting its
  outline or times a `prepare` permit for that input; the page then shows nothing saved before.
- The shared picture reader serves no protected game, with or without a permit: a count on one brings its own reader and asks with its rule's name.

## 2027-01-01 — Games confirmed in Team Tech Tools are followed

- For a joined recording Soccer-Cam reads which games a manager confirmed. One game: the whole recording is that game.
  Several: a video of each, every part registered before anything is cut. Games set on Soccer-Cam's own page are
  registered the same way. Confirmed games that don't fit the recording can be entered there instead. The check-in says that this install can do it (`can_split_recordings`).
- Requests: one read when a recording is joined, then one only when the schedule counter has moved, and one for each
  waiting recording after a restart. For a split, one more for each game. No timer.
- When more than one scheduled game was on during a recording, Soccer-Cam no longer takes the nearest one, also with
  phone questions on. The recording waits for a person, here or in Team Tech Tools, and the phone gets one message.
- A moved schedule counter now also ends the wait before the next look for a scheduled game.
- Not with one camera shared by several teams: there the game is chosen on Soccer-Cam's page first.
- Tested against a stand-in for Team Tech Tools that follows the agreed contract, not against the real one.

## 2027-01-01 — One recording can hold several games

- "Process this game" has *Add another game*. Each game gets an opponent and a start and end, set on a slider with a
  still of that moment. Each then has its own folder, cut, title and upload; what is between the games is not
  processed. An end set there always cuts, also with `trim_end_enabled` off. Design in `docs/FIELD_AND_GAMES.md`.
- Tested with a made-up recording: joined, split in the browser page, and cut into two videos that start and end where
  they were set. Not tried on a real morning with two games.

## 2027-01-01 — A save of a recording's state no longer undoes what another part wrote

- The downloader keeps its copy of a recording's `state.json` for a whole download, and its saves wrote that copy back
  whole. Files the camera poller had added meanwhile were erased, so they were found, queued and reported to Team Tech
  Tools again: 305 files were reported 6,145 times in one night. Nothing was lost that night, but a recording could be
  joined before all its files were there.
- A save now merges with the file under the lock, field by field: what this copy changed is written, and everything
  else, including the group's status and error, stays as it is on disk. A person's skip still wins.
- Files Team Tech Tools has already accepted are not sent again.
- Windows refuses to replace a file while a reader has it open, and that save was lost. It is now tried again for up to
  a second, and a save that still fails no longer makes the next one undo newer changes.
- A "not a game" answer, a restart and a reprocess now change `state.json` under its lock and replace it whole. A restart
  that could not open the file used to start it over without its files.

## 2027-01-01 — The field outline can be looked at and corrected

- The Status page offers a still with the outline on it. A person confirms it, or drags the corners, and the recording
  is processed again with that outline. When no field is found, they can show where it is.
- A size or an outline saved while the recording is being processed is used: after its current step the pipeline goes
  back to the first step that would now run differently.
- Tested with a made-up field in a browser, by dragging the corners: all ten points came out within 0.1 px of the real
  line. Not tried on a real recording yet.

## 2027-01-01 — The size of the field can be given and corrected

- "Process this game" and the Status page take the size of the field, and the camera planner uses it. Nothing waits for
  it: without one the field is taken as 95 x 60 m, as before, and the Status page says so beside the game. A size given
  for a finished game plans the camera again and replaces the uploaded video. DECISIONS, same date; design and the next
  parts (outline, several games in one recording) in `docs/FIELD_AND_GAMES.md`.
- Tested with made-up recordings and stand-in steps. No film of a real recording was made with a given size yet.

## 2027-01-01 — A recording made close to the near line can be planned

- The camera planner refused a field outline that fails the planar fit ("Invalid field geometry"), and the recording
  got no film. The fit on viewing rays, made for such outlines (DECISIONS 2026-12-09 (d)), was tried there only when
  the Near detector's crop was recorded, which an ordinary run does not have. The planner now always passes the
  picture's size, as the other callers in `video_grouper/` do.
- Outlines that pass the planar fit are planned as before: on made-up outlines the camera path, the ball's track and the
  trajectory are the same byte for byte. An outline that fails both fits is still refused.
- Tested with made-up outlines up to the planned camera path. That the ball is inside the planned view is a check of the
  plan, not of what a film shows; no film of a real recording was made with it yet.

## 2026-12-30 — Test sets cannot be trained on

- Labelling sets named `__test_` or `__oldcam_` are skipped by the trainers and by the label merger
  (`training/docs/LABELS.md`). The far-ball hold-out list now also holds out every game the hare list does.

## 2026-12-28 — The fast ball search is on by default where it can be used

- Where Soccer-Cam comes with the small model, a recording is searched the fast way without any setting:
  `ball_detect`'s `fast_search`, on by default, also after an upgrade. Otherwise, and for recordings it was not
  measured on, the ball model searches the whole field as before, and the log says why. See DECISIONS, same date.
- A run that is stopped after the first reading continues with the second. Two readings that differ lead to a
  whole-field search in place of an error, and finds the clip framer cannot confirm are left out in place of
  an error.
- The small model is in the repository and the installer (`video_grouper/models/fast_search/`). A release build
  refuses to go on without it.
- Timed on one game and one laptop (Core i7-1270P with its built-in Iris Xe graphics, DirectML): 7.63 hours for 90
  minutes, from loading the models to the chosen path. Finding the field and the game's phases before that and
  making the film after it are not in that time. No other PC has been timed.
- The installer built for this change was installed over 0.7.2 on that laptop, with its settings kept. 100 seconds of a
  real game went the fast way by themselves: 509 s, the same speed, and a complete film. On the processor alone 15
  seconds took 346 s, which would be about 35 hours for 90 minutes. A service that was restarted during the second
  reading went on with it.
- A clip of half the size went to the whole-field search: about 15 times its length, so about 23 hours for 90 minutes.
  A rotated clip and one without a field stopped at the field step with their reason, and the next clip was processed.

## 2026-12-27 — The ball model can read only the tiles a small model points at (off by default)

With `ball_detect`'s `hare_model_path` set to a folder holding `hare.onnx`, `manifest.json` and `scorer.json`, a small model searches the whole field at every 8th frame, its finds are scored again over the whole recording, and the ball model reads only the tiles of the best of them and of its own best find of the look before. The recording is read twice. `hare_way` is `b-hare2s-prev` (the two best finds) or `b-hare1s-prev-fill` (the best one, and a second track from the small model's own finds where the first has no place). The clip framer chooses the path, doubting far balls only beside the field unless set otherwise.

Not done: a run of this program against the research run it was built from, and a timing on a PC without an NVIDIA card. The one-window search between looks is not part of it. The model files are not in the repository.

## 2026-12-26 — The tray shows whether the camera's recording is paused

- **Pause Recording** in the tray menu works again: every click ended in "Cannot run the event loop while another
  loop is running". The camera is now asked on a thread (`tray/recording.py`).
- The tray reads the camera's recording switch when it starts and when its menu opens, so a pause is still shown
  after a restart. A pause puts a red pause sign on the icon and in its tooltip, and is told once.
- Tested with a made-up camera only, not with a real one.

## 2026-12-26 — The camera's settings stay in the game video

- When recordings carry the camera's settings (XMP), the joined and the trimmed game and Soccer-Cam's own
  ball-following film carry them too, as one note for the whole game (`utils/settings_note.py`). Without them the
  files are as before. See DECISIONS, same date.
- Tested with made-up files only. Not yet run with a camera that writes them.

## 2026-12-26 — Long and cleared balls can be kept in the film

- New pipeline setting `select_framer_doubt_far_balls`, off by default (`anywhere`). With `beside_the_field`
  the camera keeps following a ball that is kicked far from all players, and still doubts a spare ball beside
  the field. See DECISIONS, same date.
- Tested on three recorded games. On one of them the whole ball and camera path was compared with that of the
  experiment it comes from: the same at every frame.

## 2026-12-25 — Whistle taps from Moment Tagger get their place in the video

- Taps at kickoff, halftime, the second half and the final whistle were all dropped, because the camera's
  times have no time zone. They are now placed in the combined video by the camera's zone and the video's
  timeline, with the phone's clock error taken off. How much a tap counts is unchanged. See DECISIONS, same
  date.
- The taps of everyone tagging the recording are asked for. An older server gives only those of one tagging
  session. Not tried with taps from a real game yet.

## 2026-12-25 — Tags are timed by the tune each phone played next to the camera

- Before a game's tagged moments are cut, Soccer-Cam looks in the untrimmed recording for the short tunes of
  the people who pressed Sync, and reports how far each phone's clock and the camera's are apart
  (`task_processors/services/sync_tunes.py`, detector in `utils/sync_tune.py`). See DECISIONS, same date.
- Without a press, a sound track, or a server that knows the route, clips are cut as before.
- On 15.9 hours of game sound without any tune, all hundred tunes together gave 2 false finds (0.13 per hour;
  the aim was at most 0.5), and none at the 12 dB needed when the clocks are more than a minute apart.
- Crowds and distances were only simulated: made-up tunes mixed into recorded game sound. Not tried yet at a
  real game, nor with several real phones around a camera.

## 2026-12-25 — Settings a recording carries itself are kept

- Right after a download Soccer-Cam looks for camera settings inside the MP4 file (XMP) and keeps them as
  `recorded` in the recording's `camera_settings`. Without them everything is as before. See DECISIONS,
  same date.
- Tested with made-up files only. Not yet run with a camera that writes them.

## 2026-12-25 — Every recording keeps the camera's settings

- When a camera connects, Soccer-Cam reads its picture and sound settings once and keeps them with each
  recording it fetches then, in `state.json` (`files[].metadata.camera_settings`). `training.cli.add_game`
  copies them into `game.json` (`camera_settings`). See DECISIONS, same date.
- Tested with pretend cameras only. Not yet run on a real Reolink or Dahua camera.

## 2026-12-25 — The camera records sound unless someone turns it off

- **Settings → Camera → Camera settings** has a **Record sound** switch, on by default (`record_sound`).
  Soccer-Cam sets the camera to match in setup, when the page is saved, and once each time the camera
  connects, then reads it back. Status says so if the camera doesn't take it.
- Reolink: `Enc` goes back as read with only `audio` changed. `SetEnc` restarts the stream, so a camera that
  switches recording by itself is left alone while it records. Cameras that record nonstop are changed when
  they connect, because they are at home then. Dahua: `Encode[0].MainFormat[0].AudioEnable`.
- Tested with pretend cameras only. Not yet run on a real Reolink or Dahua camera.

## 2026-12-24 — Clips from a tag file

- **Status → Clips from a tag file** opens a file of tags from Moment Tagger, finds the recording, asks once
  where one tag happened, and cuts a clip of each tag into the recording's `clips` folder. It needs no
  account and nothing leaves the computer.
- These clips are at most 3840 wide and 14 Mbit/s. Measured on a laptop: 30 seconds from a 7680x2160 H.265
  recording is 54 MB and takes 40 to 95 seconds; 29 seconds of 1920x1080 is 52 MB in 16 seconds. Other
  clips are cut as before.
- Not tried yet with a file from a real game.

## 2026-12-24 — PlayMetrics sign-in works again

- The public PlayMetrics web key that Soccer-Cam carries had expired, so no PlayMetrics login could work.
  It is now the current one. Google accepted it in one request with a made-up account; a real account
  has not been tried yet. Installed copies need the next version.
- When Google refuses the key, the log now says so instead of only "400 Client Error".

## 2026-12-24 — A new game gets its record from a committed tool

- `python -m training.cli.add_game --dir FOLDER --team heat --outline FILE` writes a game's
  `game.json` and its registry line. The earlier builder was a script on the server that was never
  committed. Checked on one Niagara Falls segment: frames, size, rate and rotation equal its record.
- New games start excluded and not trainable, with an unverified outline and no halves. A person sets
  those on the outline and halves pages. Rebuilding the whole registry with `game_registry` now keeps
  every excluded game excluded.

## 2026-12-24 — Half times and an outline an AI read are saved as such

- `python -m training.cli.save_ai_review --dir FOLDER --answers FILE` writes them to `game.json` with the
  source `ai_review`, the outline as not verified, and the note and frames each rests on. It replaces only
  a missing answer, an unchecked outline given with a new game, or its own earlier one.
- The outline and halves pages now save under the same lock, so two writers cannot undo each other.

## 2026-12-24 — "Light" stabilization no longer shifts wide videos sideways

- On videos 2,600 px wide or more, and at some smaller sizes, "light" measured about a pixel of
  sideways movement in every frame of a still picture. The smoothing hid it except in the first and
  last second, where the picture sat up to a few pixels to one side. The measured patches are now
  trimmed to a size without that error.
  "Standard", the default, had the error only at some widths that common cameras do not record.

## 2026-12-24 — Updating a worker's job runner works from Windows PowerShell

- `deploy_worker.ps1 -Mode GateQueue` failed on a worker that already had its queue tasks, and
  rolled back. It now sends the task names as plain text.

## 2026-12-24 — Pause Recording appears once a Reolink camera is added

- The tray decides whether to show **Pause Recording** each time its menu opens, instead of once
  when it starts, and uses the Reolink camera when other cameras are configured too.

## 2026-12-24 — The first page waits for the service

- After an install the tray opens setup when the service answers (`tray/first_page.py`) instead of
  at once. After two minutes it opens a page saying that Soccer-Cam is still starting, and setup
  follows by itself.

## 2026-12-24 — Saved passwords are private

- `config.ini`, its backup, the TTT, YouTube and Google Drive sign-in files and the worker tokens are
  limited to SYSTEM (or the service's account), administrators and the Windows user who installed
  Soccer-Cam; on Linux and in Docker to their owner (mode 0600). `utils/private_files.py` writes
  them all, and the service limits whatever an earlier version or a copy left open. See DECISIONS
  2026-12-24.

## 2026-12-24 — Signed-in users can restart the service from the tray

- The installer adds start and stop to what signed-in Windows users may do with `SoccerCamService`
  (they could already read its state). Nothing else about who may control it changes.
- The tray's **Restart Service** (`tray/service_control.py`) opens the service with only those
  rights, waits on a thread for it to stop and start, and says why when it cannot.

## 2026-12-24 — The status page reopens itself

- `web/page_server.py` serves the page and asks it for an answer every 15 seconds. If its listening
  socket was closed (Windows' asyncio does that after one failed incoming connection), its server
  stopped, or it stays silent for three checks, the page is opened again. A port that is taken at
  start is tried again too.

## 2026-12-23 — Video processing runs in its own process

- The service runs pipeline steps, and the game-start detector, in a child process, so opening a
  model no longer stops the status page, camera polling or a stop request. See DECISIONS
  2026-12-23 (c).
- `--tracking-check` now runs its steps in a child process too, so the build workflow checks that
  the installed program can start one.
- The log records how long each model took to open (and how much of it was loading the graphics
  libraries), and any time the service's event loop is held up for more than 5 seconds, with the
  code it was in.

## 2026-12-23 — Ball detection shows percent done and time left

- Status shows both under the recording's steps, from frames done and the speed of the last
  minutes (`inference/detection_progress.py`). Time left appears after 20 samples and 60 seconds. It is
  held in the service's memory (the process that detects sends it there), so a restarted service shows nothing from the interrupted run.

## 2026-12-23 — Ball tracking is a choice in setup

- Setup and Settings offer homegrown (picked), AutoCam or none. Homegrown needs no sign-in.
  See DECISIONS 2026-12-23 (b).

## 2026-12-23 — The full-field video uploads first

- With processing on, the full-field video uploads right after the trim. The ball-following video
  is added to the same game when processing finishes. See DECISIONS 2026-12-23.
- Checked with the simulated YouTube and game page in `tests/test_full_field_fallback.py`: early
  upload, restart in between, failure or cancel after the early upload, a new trim, a rebuilt
  damaged video, and a requested render. Not yet run against a real channel.

## 2026-12-23 — Swipe page for choosing the game ball

- `/static/ball-pick.html` on the labelling server shows two marked spots on one frame. Swipe
  toward the game ball, up for neither, down when the ball is not clear in that frame. The page
  does not say where each spot came from.
- Answers land in `D:/training_data/ball_pick/<set>/labels.json`. They are an inbox: no tool
  merges them into the game files yet.
- A set can also mark one spot and ask what is there: right for the game ball, left for not a ball,
  up for a spare ball, down when it is not clear. "Another ball in view" records that the picture
  holds a ball somewhere else, so it is not empty even when the marked spot is not a ball.

## 2026-12-21 — A lost flight is filled with a gravity arc, not a straight line

- When the framer bridges a gap between two linked ball rows and the gap's own weak detector
  candidates sit on the arc, the ball track now follows a gravity arc (`g t (T - t) / 2` above the
  straight fill, from real frame times) instead of the straight line. Other gaps (a ball hidden by
  a player, or rolling) keep the straight fill. The camera still plans from the straight fill.
- The aerial look-ahead bridge in `ball_tracker` (off in every configuration) keeps its straight
  fill: its output is smoothed as ground points and planned as the camera's path, and a lifted
  point read as a ground point lands far off the field.
- Measured in EXPERIMENTS EXP-ARC-01: closer than the straight line on 10 of 11 eye-confirmed
  flights (median 37 against 57 px) and 9 of 12 held-out human-labelled airborne runs; on the
  framer's own gaps it changed 3 flights (all closer) and 2 of 17 ground gaps (1 closer, 1 worse).
  The arc's height is still off: too low on most far flights, too high on the two near ones.

## 2026-12-21 — Ball labels read and written one way

- `training/docs/LABELS.md` is the reference for every label store. Readers now use
  `data_prep/game_sidecars.py`.
- `cli/merge_label_sets` files labelling sets' answers into the game files. It has been run dry
  only; nothing has been written. Sets it refuses or lists as conflicts need a decision.

## 2026-12-18 — Public ball-detection model and bundled person default

- Published the RF-DETR Small box-query ball detector (`ball_detect_v1.onnx`,
  SHA-256 `0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30`,
  GPL-3.0, trained on human-set labels only) as GitHub release
  `ball-detect-v1.0.0` (`--latest=false`).
- `ball_detect` now matches `field_detect`'s resolution order (`model_path` →
  `model_key` → `public_model_url` + pinned `public_model_sha256`), so the
  built-in pipeline runs standalone with no account required. Setting
  `public_model_url = ""` turns the public download off.
- For box-query detectors, `ball_detect` defaults `person_model_path` to the
  bundled `video_grouper/models/person.onnx` when unset (`person_model_path = ""`
  disables it), so `ball_select` engages the clip framer out of the box.

## 2026-12-17 — A chip that fails partway hands the video to the CPU

- If the graphics chip fails partway through ball detection (a lost device or
  a driver reset), the step reopens the video on the CPU and carries on after
  the last frame it read, with the same frame numbers, timestamps and pixels,
  instead of failing a long run.

## 2026-12-17 — Ball-detect decodes on the graphics chip

- On Windows the ball-detect step now decodes the video on the graphics chip
  (D3D11) and converts the sampled frames to the exact BGR pixels of the CPU
  decode of an intact stream, so candidates are unchanged. 1.16-1.19x faster per sampled frame on Iris
  Xe, 1.57x on an RTX 4070 laptop (EXP-DEV-14). Without a usable chip it
  decodes on the CPU as before; `hardware_decode = false` turns it off.

## 2026-12-17 — Stitch alignment floor

- A fitted stitch map whose largest offset on the field is at most 1.5 source pixels is no
  longer applied (`within_alignment_floor`, DECISIONS 2026-12-17 (c)). Sharp joins stay
  uncorrected.

## 2026-12-17 — Blank-edge checks on threads; OpenVINO not shipped

- The clip framer's blank-edge checks run on threads with identical bounds
  (EXP-DEV-13).
- OpenVINO on Intel graphics: fp32 is no faster than DirectML; fp16 made the
  ball-detect step 1.21x faster on a dev clip but fails the candidate tolerance
  fixed in advance (36 of 896), so it is not shipped (EXP-DEV-12). The add-on
  is kept on its branch.

## 2026-12-17 — DirectML ships in the Windows install

- The installed service carried only the CUDA build of ONNX Runtime, so
  computers without an NVIDIA card detected on the CPU. The DirectML build now
  ships beside it and is chosen at startup when there is no NVIDIA card, or
  when a short test in a child process shows CUDA cannot run a model. NVIDIA
  computers keep the CUDA path unchanged (DECISIONS 2026-12-17 (b)).
- Each detection report records the build, version, device and why that build
  was chosen. DirectML runs never overlap within a process.
- Pipeline steps open models through one small runtime interface
  (`video_grouper/inference/model_runtime.py`), so another platform can add
  its own runtime. DirectML tuning stopped with no gain (EXP-DEV-11).

## 2026-12-17 — Pipelined Homegrown render

- Decoding, warping and encoding run on separate threads. Limited-range 4:2:0
  sources are warped on the decoder's own Y, U and V planes instead of through
  an 8K RGB copy; stitch correction runs on those planes too. Frame count,
  timestamps, audio packets and every viewport are unchanged (EXP-DEV-10).
- On an i7-1270P under full load from other jobs, the Reolink clip rendered at
  215 ms per frame against 504 on main; Dahua at 187 against 302.
- The graphics chip's decoder (D3D11) and encoder (Media Foundation) are
  available as settings and fall back to the CPU. Both are off by default: on
  this laptop hardware decoding made whole renders slower, and the hardware
  encoder looks worse at the same bitrate (DECISIONS 2026-12-17).

## 2026-12-16 — Native Homegrown render decoding

- The renderer uses up to eight frame and slice decoding threads for H.264 and
  HEVC. Stabilization and native stitch correction share one verified source hash
  when both apply. Changes to the source file detected during a combined render
  leave the previous output in place.
- A 60-frame native Reolink comparison reproduced every pre-encode projected RGB
  byte, all video timestamps, 49 original audio packets, and 12 corrected frames.

## 2026-12-16 — One stitch map per recording

Automatic stitch preflight fits one map from crossings anywhere in the recording and ignores match
phases and halves (DECISIONS 2026-12-16 (b), EXP-STITCH-03). The report says `validated`, `abstained`
or `not_applicable`, with a stable reason code. Calibration no longer depends on the camera's frame
size (DECISIONS 2026-12-16 (c)). Cameras that cut sharply between their halves, such as the 4096x1800
one, are recognised but not corrected. Next: measuring the offset at a sharp join well enough to
correct it (EXP-STITCH-04 says what failed), and the user notification for `abstained`.

## 2026-12-16 — Whole-recording native stitch correction

Automatic Reolink preflight uses independent player crossings to verify one
recording-local spatial map. The renderer applies that map at full strength
from the first decoded frame through the last, within the validated native row
band. The report retains crossing evidence and records the full application
range or the reason it abstained.

## 2026-12-16 — Verified decoded score clock

- The service score-clock tool can use a hash-pinned native motion artifact
  to reconcile decoded pictures with original encoded packets. Each source
  packet is matched by content. Both input clock endpoints must remain in the
  output. The report records any internal omissions outside the reviewed match
  and still checks exact output timestamps.
- Packets that a trimmed input's container marks as hidden are left out, as
  they are without a motion artifact. One clock can therefore serve every game.

## 2026-12-16 — Indexed fixed-response filtering

- Homegrown selection now searches local candidate neighborhoods when filtering
  persistent detector responses. The filter keeps the existing distance, scatter,
  score, and run-length rules.
- The stock solver reproduced the camera path, sampled track, and native-frame
  trajectory byte for byte on a 2,338-frame stabilized observation replay.

## 2026-12-16 — Optional box-query detection checkpoints

- Source installations with a local Homegrown box-query model can retain raw
  candidate blocks for an interrupted run. A retry warms the detector,
  validates the source and provider, and replays an exact contiguous prefix
  on the same host. Person and Near evidence plus Standard motion use the
  complete native decode.
- A synthetic interrupted service-step run produced the same canonical
  candidates, ancillary evidence and motion track as an uninterrupted run
  with fewer box-query inference calls. The setting defaults to off.

## 2026-12-16 — Windows worker heartbeat sharing

A worker keeps its current job running when a reader briefly holds the heartbeat
file open. The next heartbeat refreshes the status. Other write failures still
surface. The regression test holds the status file open through a real Windows
sharing violation and verifies the next update after releasing it.

## 2026-12-16 — Optional CUDA graph replay for box-query detection

The local Homegrown ball detector can opt into `cuda_graph` for a fixed-shape
float box-query model on a CUDA provider. Each tile uses the same device buffers.
The detector preserves the existing input tiles and candidate ordering and retries
a failed replay with ordinary inference. The default profile continues to use
ordinary inference unless this acceleration is requested.

## 2026-12-15 — Optimized Homegrown worker configuration

Use the shared `apply_optimized_homegrown` preset constructor to write an
enabled Homegrown configuration for the standard SoccerCam service and for
pinned end-to-end runs. Supply the local B and person model files and add the
Near export for a hybrid cohort. The configuration enables the shared Standard
motion pass, stitch preflight, and fractional camera framing. The service
discovers trimmed games from its configured storage. Its recovery scan repairs
missing combined files before trim and preserves the status of trimmed groups.

`training.cli.service_score_clock` binds independent labels to a completed
service video. It verifies original segment packet identity and presentation
times, then requires both active-play halves and all 200 independent labels.
The bound clock is input to viewport scoring and preserves coordinate-free
out-of-play verdicts from the human review tool.

## 2026-12-15 — Homegrown integration review

Standard stabilization compares independent image regions on three workers in
the existing motion estimator. Standalone motion analysis also uses three
decoder threads. Fresh Homegrown detection feeds native frames to the same
estimator before subsampling. The serial and parallel tracks match exactly on
the regression fixture.

The full-game experiment's detector, stitch, render, and measurement commands
are in `training/cli/`. Pass the same `--cache-dir` to `clip_render_motion` for
both halves to reuse full-source motion on a segment that spans halftime. Cache
entries bind the source checksum, field polygon, estimator and settings. The
reader checks the original frame count, dimensions, and presentation timestamps
before slicing a track into the requested interval. New experimental stitch
profiles record the source segment checksums. The renderer verifies them and
records the digest of the exact motion track it applied. Archived profiles
remain readable for replay.

Detector B can prepare CUDA and DirectML tiles while inference consumes them in
order. CPU inference keeps serial preparation. The headless end-to-end harness
can check the configured Homegrown model files, shared Standard motion, stitch
report, and experimental camera planning together. See `tests/e2e/README.md`.

## 2026-12-15 — Homegrown service integration of full-game experiments

The service detector accepts box-query ONNX exports through its existing `model_path` setting. Optional `person_model_path` and `near_model_path` settings collect companion observations during the same decoded pass. Homegrown records model digests, raw and routed candidates, and the person observation clock. Use `training.cli.export_near_detector` to export a pinned Near checkpoint and verify its output against PyTorch. The ONNX export records the original checkpoint digest.

`select_continuity_recovery` on `ball_select` enables camera holds and recovery for unsupported transfers. The published ball trajectory keeps the native selector contract. `stitch_preflight` follows detection in the Homegrown preset and defaults off. It verifies one whole-recording map before handing a source-bound map to the renderer. Saved installation stitch profiles retain precedence. Fractional projection runs in the Homegrown renderer, which preserves source timing and audio.

Standard stabilization shares the native decode on fresh detection. The normal `motion_analysis` step verifies the track before ball selection. Requests that reuse detections can still run standalone motion analysis.

Use the Homegrown service with the pinned candidate models for release comparisons. The training cohort scores document its experimental camera-planning path. Full-game service scoring is the release validation gate.

The Lakefront p01 service trial on revision `2583e029` scored 84/92 visible
marks against 92/92 in the experiment. The B detector retained the late
ball observations. The in-field fallback selector rejected every nearby
observation above its confidence floor because it lay just beyond the
detected outline.

Homegrown and the training CLI now share the clip framer's angular
association, fixed-response filtering, player-context costs, recovery and
HiGHS camera planning. With the archived p01 observations, the shared
solver uses the original sampled clock and reproduces all 1,201 commands
and the published score. The reference acquisition and projection settings
preserve the old benchmark's native detector canvas and camera rounding.
The calibrated full-game profile uses the field-based Near canvas and
fractional projection. A source-sized reviewed outline can be provided
through `field_calibration_path` with its digest; other recordings use
field detection. The Windows service bundles the same HiGHS version used
in the frozen experiment.

Fresh service measurements must use the matching source window, reviewed
geometry and detector settings before comparison with the archived
counts. The hardware rerun and held-out full-game service scores remain
release gates.

*Last updated: 2026-12-11 — the ray slice's inside-row cost is the ray ground metres, not the dome links; the runners' cue fails its rule.*

## 2026-12-11 — The ray slice taken apart; the runners' cue

See EXPERIMENTS EXP-RAY-04 and -05 and DECISIONS 2026-12-11 (b).

- **EXP-RAY-04:** the ray model's ground metres alone lose 12 (control) and 9 (B) tracked rows
  inside the outline. The dome links win a net 8 back, and the touchline prior costs one more. A
  tighter dome cut keeps the count lost (10 and 4). No variant passes. The ray model reads about
  2x the flat model's metres per pixel inside the outline (2-4x on the rows ground metres lose),
  against speed constants set on flat metres: a likely cause, not tested.
- **EXP-RAY-05:** runners pointing at a far-band candidate pick the ball less often than the
  detector's own score (control 40 against 61, B 47 against 65), with 78-83 % false leads. No
  replay.
- **Next:** test the tracker's speed constants in ray metres, or certify 05.30's scale, before any
  further ray state work. A far-ball test with no 8 px floor, after seed 1.

## 2026-12-11 — Ray-model cells; the first ray tracker slice and a player-movement lead fail

See EXPERIMENTS EXP-RAY-01, -02 and -03 and DECISIONS 2026-12-11.

- **EXP-RAY-01:** re-tagging 05.28/05.30 on the ray model moves 82% of rows to another cell. L2,
  L3, D2 and EXP-HYB-07's far/near split now give the ray versions.
- **EXP-RAY-02:** ground or off-plane states, a dome link bound and touchline restarts gain 3-8
  rows above the far edge and in the air. They lose 4-12 rows inside the outline, so the slice
  fails.
- **EXP-RAY-03:** players' meeting point is more than 10 m off on 57 of 59 far-band rows.
- **Next:** a tracker state model that keeps inside rows (find which part of the slice costs
  them). A far-ball test with no 8 px floor, after seed 1.

## 2026-12-11 — EXP-HYB-07 seed 0: no difference shown

- B was retrained twice with B's own recipe, on two tile sets that differ only in box size. On the
  163 scored Fairport 05.30 rows, track hit is 117 for `control` (synthesized boxes) and 116 for
  `resized` (measured boxes).
- The declared rule needs `resized` to be at least 9 rows ahead, so no difference is shown. Far
  is 86 against 85 and the flights are 10 against 9. Full table in EXPERIMENTS EXP-HYB-07.
- Seed-1 reruns of both arms are running to estimate the seed spread. That spread is reported
  only; it does not change the rule.

## 2026-12-10 — Ball box sizes: measured against the image; B retrain arms queued

Branch `exp/b-measured-ball-boxes`. See EXPERIMENTS EXP-HYB-07 and DECISIONS 2026-12-10 "Detector B trained on tiles of frozen, validation and benchmark games" and "Ball box sizes are synthesized, they are wrong, and they will be measured from the image".

- Ball boxes for training are synthesized around ball centres; no existing label carries a size
  set by a person. Measured from the image around 2,213 of B's training labels (1,023 measured), the
  synthesized size is often wrong:
  - measured / synthesized has quartiles 0.79 / 1.07 / 1.66;
  - the median is 1.27 inside the field outline and 0.84 above its far edge.
  The earlier answer that box size does not matter is retracted.
- B (dd4b2c01) trained on tiles of Hilton 06.08 (frozen), Pittsford 06.01 (validation), and
  Fairport 05.30 and 05.28. Three of the ball-in-frame benchmark's four deciding games are among
  them. The past readings concerned are listed in DECISIONS 2026-12-10 "Detector B trained on tiles of frozen, validation and benchmark games"; none is re-scored.
- Next: the `control` and `resized` arms (B's recipe, 19 epochs, seed 0, without those four
  games) on FORTNITE-OP. They are then scored on Fairport 05.30's development rows and the 7
  confirmed flights, with B as a reference.

## 2026-12-10 — Field size per game; a camera-height prior; the flights' scale is not B's position

See DECISIONS 2026-12-10, "Field size per game", #329 and EXPERIMENTS "Scale and airborne position on Fairport 05.30".

- The framer and the camera calibration use each game's recorded field size, else its age
  group's prior. 2026 games stay 95 × 60 m; younger seasons are now 9v9 with a size-4 ball.
- Every pose fit holds the camera height to a soft 3.7-4.9 m prior.
- On Fairport 05.30's eye-confirmed flights, B's ball positions are not biased: median 2.4 px,
  0 along the flight. The time base (20 fps) is right.
- The painted lines leave the height per field width free on 5 of 7 games. So the flights'
  wish for a field wider than 90 m points at the flight model (no drag, no lift), which is not
  yet tested.

## 2026-12-10 — Detector B on 2x-upscaled far-band tiles: dropped

Branch `feat/far-upscale-rows`. See EXPERIMENTS EXP-HYB-03.

- Running B a second time on 2x-upscaled tiles over the far band, on Fairport 05.30 (development):
  - far hits on the 74 human-set rows under 8 px rise from 35 to 49;
  - on clip 1 the track no longer locks onto the spectators (42 frames to 0), and 13 of 13 pinned
    rows stay in frame, against 12;
  - but false far-band rows rise from 0.28 to 2.84 a frame, past the 1.5x limit set in advance,
    so it is dropped.
- B time rises 130% on the RTX 4070.
- The framing signal is a candidate for a later, separately declared arm after EXP-HYB-07: far
  tiles with their own score floor, or far tiles with a retrained B.

## 2026-12-10 — Ball geometry, optics and physics: what is measured, what is superseded, what next

See `BALL_GEOMETRY_PHYSICS.md` (facts with sources, assumptions, superseded items, order of
work) and DECISIONS 2026-12-10 (g).

- **Camera model** (PR #325, merged). On held-out painted lines of 7 games, the ideal two-half
  panorama projection with a per-game pose misses by 2.1-4.2 px median. The flat homography the
  framer uses today misses by 69-112 px. Fitted lens distortion is not adopted.
- **Scale is not certified on any game.**
  - Lines fix the shape only up to scale, and the length sits at a bound on 5 of 7 games.
  - The fitted heights miss Mark's 12-16 ft (1.3-3.2 m on five games, 9.5 m on Chili 06.20,
    28 m on RNYFC 05.01).
  - On Fairport 05.30 the 11 confirmed flights fit best at an apparent g of 2.5-6 m/s². A joint
    fit at 9.81 runs the field to its 80 m width bound.
- **Ball sizes.** B's training boxes are synthesized from the flat geometry, and its output boxes
  only reproduce that rule. Measured sizes scatter around it per label and by place (EXP-HYB-07).
- **Next.**
  1. Settle the scale on Fairport 05.30: check the flights' time base and the vertical mapping,
     then refit with flights.
  2. Certify each game.
  3. One camera module in place of the homography everywhere, with attribution re-run on it.
  4. EXP-HYB-07's result.
  5. A tracker state model on rays, then the planner, then the clip ladder.

## 2026-12-10 — Clip ladder: clip 1's ball losses, track settings, path solve fallback

Branch `feat/far-side-track-choice`. See EXPERIMENTS "EXP-HYB-02 follow-up".

- Both of clip 1's ball losses are the track choosing B rows on spectators by the near corner
  while the far ball scores only 0.1-0.3. Track settings miss 3.2 / speed sigma 12 m/s / lonely 0
  raise track hit on Fairport 05.30's 190 human-set rows from 0.700 to 0.789 and fix the first
  loss, not the second. They are passed with `clip_framer --config` (json overrides; the settings
  used are written to `diagnostics.json`), not made defaults. On a new clip with human-set rows
  (Fairport 05.28) they do not carry over: ball rows in frame 24 of 28 against 28 for the old
  camera (0 wins, 4 losses) and 26 for the step-1 settings, so the ladder stays at step 1.
- The full-frame person rows box only a few of the far-side players (median 4 boxes a frame
  inside the field), so player-based track cues are judged again on the far-band person rows
  (EXP-HYB-04).
- A tighter lens for small far balls (34 deg, floor 32) costs no rows in frame on 21 dev windows.
- A camera axis solve that HiGHS' default algorithm cannot finish is retried with other HiGHS
  algorithms instead of aborting the plan; caps are relaxed step by step only when
  `relax_caps_on_failure` is set. Each retry is recorded in `diagnostics.json`.
- `far_upscale_rows.py` writes plain-int tile origins (its json dump crashed) and writes its rows
  before failing on frames that did not decode.

## 2026-12-10 — A crop verifier on detector-B candidates: not kept

Branch `feat/b-candidate-verifier`. See EXPERIMENTS EXP-HYB-05.

- A small CNN on 48 px crops around each stored B candidate re-scored Fairport 05.30's rows
  (score = sqrt(B x verifier)), trained without any label of the half it re-scores.
- It cut the share of first-half frames with a decoy above 0.3 at the right goal line from 0.039
  to 0.013-0.017, but the real far ball's median best score fell from 0.54 to 0.26-0.36, and the
  development track-hit fell from 133 to 126-127 of 190 (far 97 to 90-91). B's rows stay as they are.
- `training/cli/b_candidate_crops.py` and `training/cli/b_verifier.py` stay for later crop work.

## 2026-12-10 — Person boxes on far players from far-band tiles

Branch `feat/person-far-tiles`. See EXPERIMENTS EXP-HYB-04.

- The deployed person pass shrinks the whole panorama into one 1280 input, so far players arrive
  about 10 px tall: it boxed 11 of 96 far players on five Fairport 05.30 frames.
- The same model on four 2560 px tiles over the far band, each resized to 1280, merged with the
  full pass, boxed 81 of 96 with no box on a non-person; native 1280 tiles (7) boxed 84 for 1.8
  times the added time. The 4-tile arm goes forward: about +0.22 s a frame on the 4070, an estimated
  0.26 s a frame in all on the 1060.
- `persons(..., scores=True)` returns each box's confidence; the default return is unchanged.

## 2026-12-10 — Clip ladder step 1: an offline clip framer

Branch `feat/smooth-clip-framer`. See DECISIONS 2026-12-10 (b), EXPERIMENTS EXP-HYB-02.

- The hybrid detection and the framer are now developed on a ladder of clips (3 min, 10 min, one
  half, the whole game), each step's video judged by eye before the next.
- `training/cli/clip_framer.py` plans a whole clip at once: one shortest-path ball track over B and
  near-band rows, then pan, tilt and lens each as one L1-smoothed path with dead zones and caps.
  `framer_measure.py` scores ball in frame and motion from the renderer's own view; `clip_render.py`
  stacks the old and new cameras in one video.
- Step 1 (Fairport 05.30, first half, 3 min): pan reversals 3.7 a minute against 39 for the automatic
  framer, pan travel 215 against 642 deg a minute; ball in frame 12 of 13 rows. The miss is a
  far-side ball the track lost to a weaker trail. The near detector changes little on this clip.
- B and person rows can now be computed over short frame ranges (`training/cli/b_person_rows.py`),
  so long games run as independent chunks.

## 2026-12-10 — Near detector round 5; label rows on their judged frames

Branch `fix/review-set-frame-mapping`. See DECISIONS 2026-12-10 and 2026-12-09 (e), EXPERIMENTS EXP-HYB-01.

- The H1 retrain missed its transfer limits (26 of 60 near balls, 11 alarm frames of 100), so
  Cleveland and Pittsford 06.01 stayed unread. Two development runs followed on the near band at
  half scale: the scale check (declared result "whole", on alarms) and round 4 (background
  canvases: kept; 40 of 54 near balls with 9 alarm frames at the picked epoch, short of the limits).
  Recall is now the limit.
- Label rows that the first consolidation wrote one or two frames late were moved to the judged
  frames in place, 3,002 rows on 10 games, each marked `frame_fix`; Irondequoit 06.15 is held.
  `game_sidecars.review_set_rows` maps review verdicts without seeking in video.
- Fairport 05.30's 39 reviewed near-ball verdicts are in its label file. Round 5 adds the 24 that
  are new near rows, drops Hilton 06.08 from training, and reads Fairport 06.06 as its transfer
  game, with the rule declared in EXPERIMENTS before the run.
- Round 5 result: the added rows were not kept (both arms found 23.9 of 28 near balls over the
  last 8 epochs) and the transfer limits were missed: 24 of 28 near balls but 6 alarm frames
  against 5 at the picked epoch. On the new game recall meets the limit; the alarms, mostly
  extra responses on frames that hold a near ball, are what fails. Neither validation game was read.
- Round 6 (not kept): round 5's alarm frames, looked at one by one, are mostly near players'
  shoes and feet, plus 2 spare balls. Keeping 128 or 512 of the strongest background cells per
  image, instead of 32, did not lower the alarms: both had more mean alarm frames than control
  (9.3 and 11.1 against 7.9), by less than the about 4 frames that two runs of the same recipe
  differ by; see EXPERIMENTS EXP-HYB-01.

## 2026-12-09 — Code-only runner redeploys keep their task

Branch `fix/handover-same-name-redeploy` (`training/worker/sc_worker/handover.ps1`, FLEET.md).
- A same-name redeploy rolled back with "The user name or password is incorrect": the handover reset
  each existing task's action with `Set-ScheduledTask`, which Windows refuses on a Password-logon task
  without the password (reproduced on a throwaway task). The action is now left alone when it already
  runs this runner for its queue; a different action is refused before any change.
- Test: `same-name` asserts no action update; new `same-name-new-action` asserts refusal with nothing
  touched. The harness's `Set-ScheduledTask` mock now fails the way Windows does.

## 2026-12-09 — A resumable job can yield to the queue

Branch `feat/runner-yield-exit-and-startable-query` (`training/worker/sc_worker/queue_runner.ps1`, FLEET.md).
- Exit 75 from a `resumable` job requeues it unchanged instead of moving it to `done`/`failed`; it runs
  again after any startable job that sorts before it. A job that is not resumable still fails on 75.
- `queue_runner.ps1 -Startable [-Before <job>]` answers "what could the runner start now" with the same
  rule the dispatch loop uses (shared `Get-Candidates`); it only reads. Jobs get `SC_QUEUE_*` env vars
  to call it.
- Tests: `tests/test_worker_handover.py` (yield then resume, 75 without `resumable`, the query's rules).

## 2026-12-09 — Field geometry handles a camera at the near touchline

Branch `fix/panorama-aware-field-geometry`. See DECISIONS 2026-12-09 (d), EXPERIMENTS EXP-GEOM-01.
- `build_field_geometry(..., image_size=(w, h))` fits on panorama viewing rays when the planar
  pixel fit fails. `heat__2025.07.22_vs_Fairport_away`: 1302 px (rejected) -> 289 px (valid).
- The 75 outlines that already passed give byte-identical geometry (matrices, mapped points, size
  prior, support), with or without `image_size`.

## 2026-12-09 — Docker image build no longer depends on software-properties-common

Branch `fix/docker-apt-without-software-properties`. See DECISIONS 2026-12-09 (c).
- "Build Docker Container" failed repeatedly on a 404 for `dbus` from security.ubuntu.com, whose
  hosts were out of step. The image now adds the deadsnakes PPA by key and source line, so
  `dbus` and the rest of `software-properties-common` are not installed, and apt retries
  failed downloads.

## 2026-12-09 — Follow-up to the requested stabilized render's publication

Branch `fix/stabilized-recheck-restart-and-unsent-publication`. See DECISIONS 2026-12-09 (b).
- A restart from Upload during a blocked upload's re-check now uploads again as its own attempt.
- A game publication the destination did not take keeps the group open and is sent again every
  15 minutes, for up to 24 hours after the video went live; one it never takes (TTT off, a
  mixed-camera recording) completes the group at once.
- A pass whose attempt a restart replaced while it ran uploads nothing (no orphan upload).
- A blocked result whose report TTT did not take is reported again at the next re-check (and a
  changed requested render's at the next pass) until TTT takes it, without a new phone notice.
- A restart from Upload of a blocked game asks YouTube at once and reports its result, also when
  it lands while a re-check is waiting on YouTube.
- Re-checks that find nothing new no longer report the upload step (each report raised a TTT
  alert), for a requested render, an ordinary blocked game and a failed run's blocked full-field
  video alike; a different block is reported once. Verified with simulated
  YouTube and TTT on temporary folders (`tests/test_stabilization_publication_restart.py`,
  `tests/test_youtube_availability.py`, `tests/integrations/recordings/`).

## 2026-12-09 — Requested stabilization renders, publishes, and retries on its own upload attempt

Branch `feat/request-bound-stabilization-publication`. See DECISIONS 2026-12-09.
- A requested strength on Homegrown runs `motion_analysis` and a stabilized render, bound to the
  exact source bytes and frame clock. Its upload replaces the recording's video only once it
  plays, the game's publication is delivered and TTT shows the new id (waited on for at most
  24 hours); a blocked upload keeps the previous video and is asked about again every 6 hours.
- Restart from Upload after a blocked upload now uploads the same render again as a new attempt
  and settles the restart from that attempt only. Before, the restart set the group to
  `pipeline_complete`, the upload step returned without retrying, and the restart never settled.
- After an independent review: an upload receipt kept on a retried task is bound to the attempt
  it was made for (it was published as a newer request's video); the group completes only after
  the game's publication is saved; the attempt is judged on the stabilized video alone; raw
  detections are reused only from the same model version.
- Covered by tests: a lost upload-step report, an identical re-render, a late upload from an
  earlier request, a stop right after the upload, a run queued during the upload, a render made
  with uploads off, and a refused request (which no longer holds back the full-field video or
  later runs).
- Verified with simulated YouTube and TTT on temporary folders (`tests/test_stabilization_publication_restart.py`,
  `tests/test_render_motion.py`). A real upload and playback of a stabilized render is not part
  of this change.

## 2026-12-09 — Ball work now runs as one loop over a hybrid of detection and framing

- DECISIONS 2026-12-09 records Mark's direction and the four fixed measures; EXPERIMENTS
  EXP-HYB-01 has the order of experiments and the finding behind the framer's next change.
- H1 missed the Cleveland gate (2026-12-09): 0 of 28 near balls found after routing, and an alarm
  on 18 of 117 frames. The checkpoint found its own training games' balls and did not carry to
  another game. EXPERIMENTS EXP-HYB-01 has the measurements and the one retrain, declared before
  it runs: near and far frames from seven of its eight games, scale and shift augmentation, the
  checkpoint chosen on a game outside the gradient, and a second validation game (Pittsford
  Mustangs 06.01) that must pass with Cleveland.
- Running: the automatic framer on the whole Hilton 06.08 game (F1). The framer's next change
  (F2) is advanced only if its three development checks hold.

## 2026-12-09 — A GPU worker whose root is on a drive the deploying PC lacks can be deployed

- `deploy_worker.ps1 -Mode GateQueue` built the worker's runner, staging and queue paths with
  `Join-Path`, which resolves the drive on the PC running the deploy. A worker root on a drive only
  the worker has (the GPU training server's `G:` work disk) failed before anything was sent. Those
  paths are now joined as strings with an explicit separator (a bare `G:` root gives `G:\runner`,
  not the drive-relative `G:runner`); paths on the deploying PC are unchanged.
- A dry run before the first install to a new queue path always failed: the deploy skipped creating
  the queue's dirs on `-DryRun`, and the handover's dry run then found no `pending` to read. A dry
  run now creates the empty queue dirs too (no job moves, no task changes), and only after every
  check has passed: the `-KillMatch` requirement for a legacy task moved ahead of the creation.
- The script's header now says what a dry run does change: it creates the empty queue dirs, leaves
  a staging dir, and registers and runs the one-shot handover task in its dry-run form.
- Test: `tests/powershell/deploy_gatequeue.ps1`, run by `tests/test_worker_handover.py`, runs the
  deploy with the remoting and task cmdlets replaced. Three cases: a bare root on a drive letter the
  test PC lacks (checks the plan it would send: runner and staging dirs, installed files, busy and
  hold dirs; the previous script fails with "Cannot find drive"), a local root where the queue check
  runs for real (fails on the previous script because the dry run left no queue dirs), and a legacy
  task without `-KillMatch` (refused before any queue dir exists).

## 2026-12-06 — Ball-in-frame design written; none of its experiments has run

Branch `design/ball-in-frame-system`. Docs only: `training/docs/BALL_IN_FRAME_DESIGN.md` and
its DECISIONS entries, 2026-12-06 and 2026-12-06 (b) to (e).
- **What it is.** A design for keeping the ball in the rendered frame with smooth camera
  motion, a development benchmark of four non-gate games, and an experiment plan. It changes
  no code, model or gate arm.
- **Preconditions before anything in it is decided.**
  - **No development-list labelling until the shared reserved-frame-id check exists
    (clean-provenance work, its own change after the exclusion-list merge).** The check
    must cover every writer of a frame list on the four deciding games (design section 6).
  - B_selB's detector at one frame in four on the four deciding games: four runs through
    the product command, about 70 GPU hours at the rate measured on its gate chain, queued
    behind the gate. The rate is measured again on the first run.
  - Every arm, recipe, fitted value and the order of experiments is written into
    EXPERIMENTS before the first label on any working frame, including the Fairport 05.30
    frames shared with EXP-BALL-80.
- **What can run now, on existing outputs and labels:** the first screen (E0) and the
  re-acquisition-cap replay (E0b) as screens. They adopt nothing.
- **Mark's labelling, when the preconditions are met:** 400 working frames once (about 29
  minutes), then the confirmation set in two batches of 200 (14 minutes each, the second
  only if the first is undecided).

## 2026-12-06 — An AutoCam re-run that can't happen fails at once, with what to do

Team Tech Tools can ask any install to re-run a game with AutoCam ("Re-process with a different
provider"). Three ways that went wrong, all fixed:

- **AutoCam not set up:** the service handed the step to the tray anyway, where it failed with
  only a log line. A step can now say why it can't run (`unavailable_reason`), checked before a
  handoff. The AutoCam step fails at once with "AutoCam isn't set up on this camera's computer:
  install and license it and set its path in Soccer-Cam's settings, or re-run with the built-in
  pipeline" (or that it isn't at its configured path). Team Tech Tools shows a failed step's error.
- **No tray running** (a service-only install, nobody signed in): the game waited at
  `awaiting_tray` forever. The service now reads the tray's lock file (its PID, checked against
  PID reuse); once no tray has been running for 10 minutes the step fails with a message saying
  so. A running tray working through a queue of renders is never timed out.
- **Licensed installs too:** a preset swap built a fresh AutoCam step without the install's
  `[AUTOCAM]` path and licence, and the tray only ran a pipeline processor when a configured step
  needed it, so even a set-up install's re-run could not run. The swap now takes `[AUTOCAM]`'s
  settings, and the tray runs its processor whenever AutoCam is set up.

AutoCam stays an option: an install with a valid licence can use it (Mark, 2026-12-06). Tests in
`tests/test_autocam_rerun_failures.py`.

## 2026-12-06 — The e2e test no longer rewrites its checked-in config, and says when it has no clips

`tests/e2e/test_runner.py::test_complete_pipeline` failed in any fresh clone or worktree: the
camera simulator serves `tests/e2e/test_clips/*.mp4` as its recordings, which are large and
gitignored, so it listed no files and the run timed out after 90 s with every stage pending. It
now skips with that reason when there are no clips. Every run also migrated and rewrote
`tests/e2e/e2e_test_config.ini` (schema v2 against v6, dropping its comments). The file is now at
v6, a unit test keeps it at the current schema, and the runner gives the apps a temp copy (they
also keep a lock file beside it) and asserts the checked-in file is unchanged after the run.

The runner also stopped, before and after every run, any python.exe on the machine whose command
line mentioned `video_grouper`, `run.py` or `tray.main`, and every `GUI.exe` (AutoCam) by name:
on a shared machine that stops other work (a GPU job importing `video_grouper`, another
checkout's app). It now records the processes it starts with their creation times
(`tests/e2e/owned_processes.py`), adds their descendants while it watches the run (AutoCam's
GUI is a grandchild), and stops only those, and only while each PID still belongs to the same
process. `kill_test_processes.py` does the same. Tests in `tests/test_e2e_owned_processes.py`,
with real processes, including a look-alike with the same command line that must survive.

## 2026-12-06 — Moment clips upload to YouTube again on installs with a publisher token

A clip's YouTube upload failed with a 401 ("Expected OAuth 2 access token") on every try, while
the full-game upload from the same token worked (local integration walk). `load_youtube_credentials`
adds the saved quota project with google-auth's `with_quota_project`, whose copy drops the token's
expiry. A token with no expiry reads as valid forever, so neither `ensure_valid_token` nor the
upload's `_refresh_if_expiring` refreshed it, and the upload transport does not replay a 401. A
full-game upload first checks the channel's long-upload status through the normal client, which
refreshes on a 401; a clip is short, makes no such call, and sent the expired token. The copy now
keeps the expiry. Tests in `tests/test_youtube_quota_project.py`.

## 2026-12-06 — Settings shows every optional field (`X | None`), update_api_url among them

The dashboard's Settings editor recognised only `typing.Union` as an optional type. Every optional
field in `config.py` is written `X | None` (origin `types.UnionType`), so all of them were silently
left off the form: `APP.update_api_url` (needed to point an install at a local release server),
`APP.storage_path`, the TeamSnap and PlayMetrics credentials and team fields, `NTFY.topic`, and
others. The editor now treats both forms alike (`config_editor._is_union`). An optional text field
left empty saves as unset, so its key stays out of `config.ini` rather than being written empty.
Secret fields keep their rule: shown masked, and left blank they keep the stored value. Tests in
`tests/web/test_config_editor.py`, including one that fails if any scalar or optional-scalar field
of any section is missing from the form.

## 2026-12-06 — Dev builds carry their own version, so an install can update to one locally without a loop

Every dev build was stamped 0.0.0, and the updater compares only that: an install could not
tell the dev build it runs from one it is offered, so serving any build above 0.0.0 to test an
upgrade offered the updated install the same build again. Mark: "We need to figure out how to
update locally without getting into a loop".

- A dev build is now the next patch release after the newest `vX.Y.Z` tag plus its commit
  count, and the app reports `X.Y.Z.devN` (`scripts/stamp_version.py`,
  `video_grouper/version.py: app_version_string`): above the last release, below the next, in
  commit order between dev builds. Tag builds are unchanged. The installer's version resource
  stays numeric (`X.Y.Z.N`).
- The updater also reads `vX.Y.Z.devN` tags. GitHub only ever gets release tags, so what an
  install takes from GitHub is unchanged, and a dev install still takes the next release.
- CI writes `version.json` beside `SoccerCamSetup.exe` in the build artifact;
  `scripts/serve_test_release.py` advertises the installer under that version only (a
  different `--version` is refused), so after the update the next check finds nothing newer.
  `--legacy-bootstrap` serves it once as `v0.0.1` to an install from before this change.
- How to: `docs/DEVELOPMENT.md` "Testing an upgrade locally". Tests:
  `tests/test_dev_build_version.py`.
- Side effect: a dev build now reports `X.Y.Z` (the release it leads up to) instead of `0.0.0`
  where the plain version is used: device health (`__version__`) and the model licence
  request's `pipeline_version`.

## 2026-12-06 — A camera that is turned off can be turned back on from the dashboard

A camera set to `enabled = False` in `config.ini` was invisible in the dashboard: the service
doesn't start a camera that is off, so the Cameras card (built from live status) said "No
cameras configured yet", and the only ways back were editing `config.ini` as an administrator
or "Add a camera", which makes a second camera and asks for the password again. Mark: "A user
needs to be able to change this setting!"

- The Cameras card now lists every `[CAMERA.*]` in `config.ini` (name, type, IP, status), a
  camera that is off included ("Off"), with **Turn on / Turn off** per camera.
- `POST /cameras/{name}/enable|disable` flips only that camera's `enabled` and keeps the rest
  of its section (the button's address carries the name URL-encoded, so a name with
  "#", "?" or "/" still reaches it), its stored sign-in included (the same load/save Settings uses). The service
  sees `config.ini` change and restarts itself, as after a Settings save. The dashboard's
  Origin check covers it like every other change.
- "Add a camera" stays, for a camera that is genuinely new.
- Tests: `tests/web/test_auth_server.py` (listed when off, turn on keeps every other field,
  off and on again, a name with "#" and "/", unknown camera / action / cross-site post
  refused, no config path).

## 2026-12-05 — A highlight reel left rendering resumes, or Team Tech Tools hands it back

A reel whose render stopped part-way (crash, restart, auto-update, sleep) stayed "Rendering" in
Team Tech Tools for good: the re-claim got 409 and was skipped, and only the dead run could have
reported. Team Tech Tools now treats a claim as a 20-minute lease, extended by progress; the
install holding it may claim again; a lapsed reel goes back to pending, and fails on the second
lapse. On this side (updated 2026-12-06):
- **The poll lists this install's own unfinished reels** (`include_claimed`), and the persisted
  queue re-runs one that was in progress.
- **A render receipt** (`highlights/receipts/<reel id>.json`) is keyed by the render: the clips,
  their offsets, each source's content (its size and a hash of 1 MiB at its start, middle and end)
  and the renderer version (`RENDER_VERSION`), not the sources' names or times. It makes a resumed run report an upload Team Tech Tools never recorded instead of
  uploading again, and upload a cut still on disk instead of cutting again.
  - **The YouTube upload session** is saved in it once YouTube opens the session and before any
    byte is sent, and the attempt's start before that. After a stop, the next run asks YouTube
    about that session: finished, its id is used; partly sent (same cut), the upload continues.
  - **Every upload is tagged with its reel and render** (`soccercam-reel-<reel>-<render>`), and
    before any new upload the channel's uploads are searched for that tag: an earlier upload found
    there is used instead (an expired session, a lost answer, another install's run, a corrupt
    receipt). The search goes back to the reel's creation (the whole channel without it), however
    many pages; one that can't get there uploads nothing and is tried later. When an attempt had
    no outcome, it looks again over about two minutes first. Nothing is ever deleted from YouTube;
    extra copies are logged. Signed in to another channel than an attempt went to, the reel is
    not uploaded and says why.
  - A saved id whose processing check never finished is checked again before it is reported. A
    rejected or discarded id is recorded in the receipt and never reported, reused or adopted.
  - Nothing an earlier render left unrecorded is discarded (kept as `superseded`). A receipt that
    is there but can't be read stops the run; a corrupt one is kept aside and the channel searched.
  - When YouTube can't say whether an earlier upload finished, or whether it kept a video (every
    check failed), or an upload was interrupted once its session was open, the reel is tried
    again later (no sooner than YouTube asks), not failed and never reported on a guess.
- **Only the current claim uploads.** A claim without a token is refused. Every report carries the
  install's id and the claim's token; right before uploading, a progress report must be accepted,
  and a refused one (409), a failed check or a failed lookup stops the run before anything is
  uploaded. Each trim and the join also start only after TTT took a report. Chunks are sized from
  the measured rate to take about 2 minutes (256 KiB multiples, up to 8 MiB); each is sent only
  after TTT took a report for the one before, and a heartbeat renews the lease every minute while a
  chunk is in flight. A refusal, a chunk report that fails three times, or ten minutes without TTT
  confirming the claim stops the upload (the session is kept, to resume later). A check that
  failed (the claim may still be ours) means try later, not fail.
- **Fence and takeovers (2026-12-06):** every request on an upload session (each chunk, the
  status query, a resend) waits for TTT to take a report from the claim, and the stop is checked
  again after the report; the transport never re-sends beneath the fence (token refreshed first, a
  401 is unknown, httplib2's reconnect retry and redirects off). Chunk size is fixed per session; a live 308 is waited out or, claiming the whole
  file, probed later. Each render request has its own tag; a request keeps the sources it was
  first cut from, and a resume cut from other sources asks the earlier cut's session and searches
  its tag first. Receipts never drop an upload TTT didn't take. Upload reports carry the channel:
  TTT records each claim's channel, a takeover searches patiently, and a takeover on another
  channel tells the reel's owner (nothing is deleted). Quota at any step waits for the reset; a
  search fits in a fifth of the daily quota. The remaining duplicate windows are listed in
  DECISIONS ("What can still upload a reel twice").
- **Work is listed at least every 15 minutes while reels are handled**: a render that stopped on
  another computer is lapsed only when someone reads its reel.
- **A reel whose result never got through** (its complete and fail reports both failed) is listed
  again every minute until it is settled or no longer listed.
- **Cuts go to `highlights/<reel id>/`** and are pruned at startup 30 days after the result is
  recorded (`[STORAGE] highlight_cut_retention_days`); only reel-id folders inside `highlights/`
  are touched, and a receipt that can't be read or holds an unrecorded upload is kept; one
  recording an earlier render's upload (`superseded`) keeps its receipt and its cut. Nothing
  is pruned through a symlink or junction; corrupt receipts set aside and settled superseded
  entries are bounded (never one that may record an upload); rejected ids aren't.
- Tests: `tests/test_highlight_reel_processor.py`, `tests/test_youtube_upload_session.py` (the
  real insert request over a scripted transport; YouTube simulated),
  `tests/test_highlight_reel_real_media.py` (real cut and concatenation on generated video),
  `tests/test_ttt_poller.py`, `tests/integrations/work/test_ttt_work_source.py`, and
  `tests/integration/ttt/test_ttt_highlight_reel_resume.py` against the real Team Tech Tools
  handler on a local stack.

## 2026-12-05 — ball_detect converts only the frames it reads, and decodes ahead when inference runs on a GPU

Product follow-up from EXP-DEV-5 (experiment branch `experiment/clean-ball-labels`). Branch `perf/ball-detect-threaded-decode`.
- **What changed:** `ball_detect` decoded every frame of the game in the detection loop, with the
  decoder's default slice threading, and converted each one to BGR. Now a frame is converted
  only when the detector reads its pixels (`BallDetector.reads_pixels`). The heatmap detector
  stacks each sampled frame with the 2 before it, so at stride 4 it reads 3 of every 4 frames
  (every frame with the stabilizer on); the box detector reads 1 of every 4.
  When inference runs on a GPU provider, decoding also runs on its own thread
  (`decoded_frames` in `video_grouper/inference/ball_detector.py`) with 8 frame threads, at
  most 4 frames ahead of detection (at most 7 BGR frames alive, about 350 MB at 8K). On the
  CPU it stays serial (`inline_frames`). The step's `decode_threads` setting (0 = automatic)
  forces decoding ahead on any provider.
- **Same detections.** Tests compare both decodes against the old serial loop at strides 1, 2,
  3, 4, 5 and 8, with and without the stabilizer, and across a timestamp gap. They run on a
  lossless clip and an inter-predicted H.264 clip, with a model where every stacked plane
  moves the scores. Each defect put back into the code fails at least one test.
  On a real 8K clip (200 frames, the heatmap model at stride 4, band 1920 wide) both paths
  give byte-identical candidates: 50 frames, 1,176 candidates, the same sha256.
- **Only on damaged files can output differ.** Intact frames decode to the same pixels.
  - With frame threads, FFmpeg can conceal a damaged frame differently. The difference carries
    into the frames predicted from it, up to the next keyframe.
  - A hard read error can end decoding a few frames sooner. The step fails either way.
- **Missing timing is recorded.** Frames with no timestamp, and streams with no frame rate, are
  still processed. The artifact now records `timing: {fps_assumed, frames_with_estimated_time}`,
  and `run_pipeline_chain` refuses such candidates unless run with `--accept-estimated-timing`
  (DECISIONS 2026-12-05). A video with no frames fails the step.
- **The file is never closed under the decoder.** The decode thread opens the video itself and is
  the only thing that closes it, in its own `finally`. Closing the decoder stops it and waits up
  to 30 s for a stalled read, then moves on; the thread still closes its file when the read
  returns. No interrupt anywhere in cleanup can close the file under a running read.
- **Measured** on the i7-1270P / Iris Xe laptop, a full 5-minute 8K HEVC segment (5,860 frames).
  The figures are decode plus conversion alone. Other sessions loaded the machine to between
  25% and 51% CPU, noted per row where it differs.

  | | fps | cores used | peak working set |
  |---|---|---|---|
  | before (serial, slice threads, every frame to BGR) | 8.8 | 0.9 | 0.21 GB |
  | after, 8 frame threads (used with GPU inference; system at 25% CPU) | 18.7 | 1.2 | 0.52 GB |
  | after, one thread per core (FFmpeg's automatic count; system at 51%) | 19.5 | 2.8 | 0.86 GB |
  | after, 4 frame threads (system at 48%) | 10.6 | 1.4 | 0.35 GB |

  The count is capped rather than automatic because each frame thread holds its own frames. The
  automatic count grows with the core count, and with it memory, which is tight on 16 GB
  laptops.
- **End to end it depends on inference speed.**
  - With the product's default runtime this laptop runs the model on the CPU. At the native 7680-wide band, one
    1024-px tile takes 5.3 s and 1.3 GB, about 50 s per detected frame. The old decode
    (0.46 s per detected frame) was under 1% of that.
  - The gain shows where inference is fast: on a GPU, or through OpenVINO.
  - **GPU inference (DirectML on the Iris Xe, native band):** 4.7 s per detected frame with 8
    threads, 5.0 s with 4; detections identical. A 10 ms timer in another process woke 0.5 ms
    late at the median with either count (p99 11.5 ms at 8 threads), the same as idle.
  - **CPU inference (1920-wide band):** decoding ahead was 1.2-1.4x faster end to end, but the
    model fills every core and decoding ahead filled the gaps other apps used to run in: the
    timer's median lateness went from 0.7-12 ms (serial, 3 runs) to about 27 ms (5 runs). So
    the CPU keeps the serial decode by default. Decoding ahead plus below-normal priority
    (which keeps the PC responsive but makes a game take 2.5-5.5x longer on a busy PC) is
    proposed separately, for Mark to choose.

## 2026-12-05 — Team Tech Tools restart requests finish, on the install that holds the footage

A camera manager's **Restart from here** stayed "claimed" for good:
the restart was applied, then reported `completed` straight from `claimed`, which TTT refuses
(claimed -> running -> completed), so the request never settled and blocked any later restart. A
second install of the same team also claimed the owner's request, found no folder and failed it.
Team Tech Tools now runs a restart request through claimed, running and completed. On this side:
- **The folder is looked up before claiming.** An install without the recording leaves the
  request alone. Claims and reports carry this install's id; TTT gives a request only to the
  install that downloaded the recording. A recording with no install on record goes to the first
  install that has its footage, which then owns it.
- **A restart completes when the re-run reaches a new upload**, not when it is applied: `running`
  (with the step) until then; `completed` with outcome `uploaded`, or `upload_blocked` when
  YouTube rejected the upload or is still processing it; or `failed` / `cancelled`. Any final
  status from `claimed` goes through `running`.
- **Applied once per request, reported until TTT has it.** A receipt in the recording folder
  (`restart_request.json`) records the request, whether it was applied and the last status TTT
  acknowledged. A service restart or a lost response resumes from it.
- **Restart from Download fetches only the missing camera files.** Files still on disk are kept;
  missing (or given-up) ones go back to pending. An unreachable camera is normal (at the field or
  off): the request stays running, "waiting for camera", and never counts a strike. It fails only
  when the camera answers and no longer has the files ("Camera no longer has N of M files") or a
  download fails after it answered.
- Tests: `tests/test_restart_request_lifecycle.py` (folders on disk, fake work source; includes the
  two-install case), and `tests/integration/ttt/test_ttt_restart_request_lifecycle.py` against
  the real TTT handler on a local stack (simulated folders, no camera, no YouTube).

## 2026-12-04 — Ball detection on the CPU is reported; the installer has no working GPU path

Branch `fix/ball-detect-cpu-fallback-detection` (DECISIONS 2026-12-04).

**What a customer install gets (checked on the installer CI built from main, run 47427024284).**
`_internal/onnxruntime/capi/` holds onnxruntime 1.24.4 with `onnxruntime_providers_cuda.dll`
(313 MB) and the TensorRT provider. It has no `cudart64_12`, `cublas64_12`/`cublasLt64_12`,
`cufft64_11` or `cudnn*64_9` DLLs, and no DirectML. With that DLL set:
- **NVIDIA GPU, no separate CUDA 12 + cuDNN 9 install:** session creation fails to load the CUDA
  provider (`cublasLt64_12.dll` missing) and drops it. Detection runs on the CPU. This happened on
  the GPU server, which has no CUDA on PATH, in a venv with only the product's dependencies.
- **Intel/AMD GPU or no GPU:** the CPU, always.
- CUDA runs only when CUDA 12 runtime + cuDNN 9 DLLs are on PATH. On the GTX 1060 they came from
  torch's `lib` folder.

**Measured on the 200-frame `tiny__h1` clip (8K Reolink, stride 4 = 50 detected frames, hn4 model,
the product `ball_detect` step):**

| case | machine | providers | s per detected frame |
|---|---|---|---|
| GPU OK | GTX 1060, CUDA 12.6 + cuDNN 9.10 from torch on PATH, GPU shared with another job at 100% | all 156 nodes on CUDA, no alert | 2.37 |
| as installed | same server, no CUDA DLLs on PATH (the ball-gate smoke run of the same clip and model) | CUDA dropped, CPU (i5-7600K) | 8.7 |
| as installed | i7-1270P laptop (Iris Xe), product venv | CUDA dropped, CPU | 26.2 |
| GPU OK, DirectML | same laptop, onnxruntime-directml 1.24.4 instead of onnxruntime-gpu | all 96 nodes on DirectML, no alert | 4.9 |

On the laptop the NTFY alert and the dashboard record were written 23 s into the run, at the first
detected frame.

**The fix in this branch** (detection and reporting only; packaging is unchanged):
- `ball_detect` profiles the first detected frame to read the provider of every node.
- It re-checks the providers every 100 detected frames.
- It writes the result and the measured speed to `detections.json` (`model.execution`) and to
  `<storage>/ball_detect_execution.json`.
- The dashboard shows a banner while the last detection ran on the CPU.
- The camera manager gets one NTFY alert per cause.

**Open: a GPU runtime for the installer.** Four options are measured and pending in DECISIONS
2026-12-04 ("pending"); the measurements and how to repeat them are in EXP-DEV-2. The ball
detector is being redone, so the choice waits for it and is re-measured on DirectML then.

## 2026-12-04 — Team Tech Tools: stop repeating requests that can't change

One idle install was making about 1,000 TTT requests an hour (about 24,000 a day), which used up
the API host's monthly compute. Two loops are fixed here; the poll intervals themselves are being
replaced by a single sync call in separate work. Branch `fix/ttt-idle-lookups`:
- **A recording with no scheduled game is looked up less and less often.** The state audit asked
  every minute for every such folder. Its repeat lookups now wait 1 minute, doubling to hourly;
  for a recording over a week old, 1 hour doubling to daily. A first lookup, a resumed recording
  and a restart still ask at once, and so does a folder whose footage changed. A game added to
  the schedule afterwards can take up to that wait to be picked up. A lookup that failed (TTT
  unreachable) is not taken as "no game": it is retried at least every 10 minutes (hourly for an
  old recording).
- **A full-capture lookup asks for the team list once**, not twice.
- **A reel this install can't render is not fetched on every work poll.** TTT keeps it pending
  (another install may hold the footage), and its clips were fetched again each minute. They are
  now re-checked against local files, and fetched again when the footage turns up, when the reel
  is retried or re-rendered, or every 10 minutes (the listing doesn't show a clip edit).
- **Installer and updater end-to-end tests** ran nowhere and had broken. The updater tests now
  stand in for the packaged Windows app. The installer round trips are skipped without
  administrator rights or where Soccer-Cam is installed (they would remove parts of that
  install), and the Windows build runs them, required to run.

## 2026-12-04 — Team Tech Tools integration: no more silent failures

Fixes from the 2026-12-04 integration audit, on top of the consolidated TTT work (branch
`fix/ttt-launch-integration`). Branch `fix/ttt-launch-silent-failures`:
- **Clip requests say why they're late.** When the install can't deliver a request (no trimmed
  game video yet, no recording, an upload that failed, Drive not linked, a clip it couldn't cut,
  a delivery method it doesn't know), it tells TTT the reason once per reason; the requester sees
  it on the request page until the request is delivered. An exact-recording request passes its
  reason when it hands the claim back. Before, each of these left the request "pending" or "in
  progress" with nothing to say why.
- **A session TTT refuses ends.** A refresh token TTT rejects (403 `invalid_grant`) signs the
  install out, so the dashboard asks for a sign-in; before, it retried every minute while still
  looking signed in. Offline, 429 and 5xx keep the session. A 401 on a call refreshes once and
  retries once.
- **No "ready" without a video.** A moment clip or reel whose upload returned no YouTube id is
  reported failed, not ready with nothing to watch.
- **Reel claims from an install that can't name the camera** omit `camera_id` (it sent `""`,
  which TTT rejects).
- **Default API host** is `https://api.teamtechtools.com`. The old default was the web app's
  host, which answers 404 for every API route, so a build without
  `SOCCER_CAM_TTT_API_BASE_URL` could never sign in.

**Order:** the paired TTT change (delivery-error route, optional reel `camera_id`, `upload_privacy`
on pending moment clips) must be deployed before this branch's release.


## 2026-12-03 — Field outline v3 from human-set polygons

v3 is trained only on Mark's hand-set field polygons from 60 games, plus 185 checked frames with no
pitch in view (EXP-FO-01, DECISIONS 2026-12-03). It was tested on 6 placements neither model trained on:
- mean pixel error 19.2 against v2's 54.2;
- polygon IoU 0.897 against 0.814;
- the gate passes on every field frame and on none of the held-out no-field frames.

The exported ONNX keeps v2's interface and passes `export_field_outline --check`.
- Model and runs: `F:/training_checkpoints/field_outline/field_outline_v3.onnx` and `.../v3/`.
- Dataset: `F:/training_data/field_outline_human_v3/`.

**Open:**
- Publish v3 as an open release.
- Move the consumers that still use v2 to v3:
  - the published model the pipeline's `field_detect` step loads under the `field_outline` key;
  - `fieldroi/` in the firmware repository (reolink-duo3-tweaks), which reads `field_outline_v2.onnx` (re-export the
    `.frw` and re-run its parity test).



## 2026-12-03 — Camera firmware moves to its own repository

`reolink-firmware-patching/` is now https://github.com/mblakley/reolink-duo3-tweaks,
split out with its history. Soccer Cam keeps no firmware code; it reads a custom
build's `build.txt` manifest (contract: `docs/CUSTOM_FIRMWARE.md`) and loads the
optional seam-calibration camera add-on from a checkout of that repository. Path
references in these docs now name the new repository. Example MAC addresses in tests
and docs were replaced with placeholders.

## 2026-12-03 — Seam calibration: math in the package, camera add-on opt-in

`/stitch` now imports `video_grouper.stitch` instead of loading files from the firmware
tree. Applying a calibration to the camera, reading its mesh and pulling the pre-blend
layers need the camera add-on from a firmware checkout (`SOCCERCAM_CAMERA_ADDON`); the
installer and the Docker image no longer carry it. See DECISIONS.md (2026-12-03).

## 2026-12-03 — Privacy: update check by choice, local fonts, no ONNX Runtime telemetry

- The Windows installer has a page that says it installs a Windows service and a logon
  task, and asks whether to check for updates (neither answer preselected). The answer
  reaches `[APP] auto_update` through the registry at the service's next start.
- `auto_update = false` now means no scheduled check at all; the dashboard's
  **Check for updates now** button (Updates panel) still runs one check and waits for approval to install.
- Dashboard fonts are served from `web/static/fonts` (OFL licences beside them).
- ONNX Runtime telemetry events are disabled at startup and before the app
  creates any model session. PRIVACY.md is updated to match.

## 2026-12-02 — First-recording guide after setup

Finishing setup for the first time opens `/setup/getting-started`: four illustrated
steps for a short test recording at home, with a fallback for a recording that is
waiting for game details. The Setup welcome page links back to it. Later setup saves
still land on Settings. The illustrations are local WebP files, not screenshots.

## 2026-12-02 — Share a camera across selected Team Tech Tools teams

In **Settings → TTT → Recording team**, select the teams that share this
installation. A recording with a single game overlapping its captured spans
uses that team and game. Soccer Cam checks the selected schedules before
assigning footage. When games overlap, the Status page offers a game picker.
The choice survives restart. Soccer Cam verifies the registered camera and
team before upload, and Team Tech Tools rechecks the game at publication.

In a signed-in local rehearsal, two successive recordings from one camera
attached automatically to different teams. A third stayed local until the
manager chose one of the overlapping games on the mobile Status page. The
worker kept all 150 generated frames for each recording. The YouTube result
was simulated, and local TTT verified the camera, team and game for every
publication. The worker requires the paired exact-game TTT API.

## 2026-12-02 — Keep a scheduled upload available for review

Soccer Cam saves the selected game before starting YouTube and keeps that
game through restart and publication retry. The paired Team Tech Tools API
leaves videos and playback timing in Camera Manager if a game is canceled,
postponed, or removed. The recording can be assigned from Recording History.

A local rehearsal removed the selected game during upload and added another
at the same kickoff. The generated full-field video stayed unassigned until
the camera manager picked the replacement. The retry test also checks that an
older API response leaves the report queued after the recording is archived.
Roll out the paired Team Tech Tools API before releasing this worker.

## 2026-12-02 — Scheduled recordings can proceed with NTFY disabled

The post-combine step and the recovery scan can use the selected Team Tech
Tools schedule. Exactly one game must overlap the verified footage spans.
Soccer Cam keeps all captured frames and checks the team's exact recording
in Team Tech Tools before beginning the upload. A YouTube playlist is optional.

In a disposable local Team Tech Tools stack, a generated recording retained
all 150 frames through the combined and full-field outputs. A simulated
YouTube upload led to a real game video and playback timeline on the selected
game. Regression cases keep ambiguous matches, skipped footage, and groups
without a verified destination on the computer.

## 2026-12-02 — An installation can select its recording team

Setup and Settings list the teams the signed-in camera manager can use.
The selected team provides the game schedule and receives new recordings.
With one assignment the installation can use it automatically. With several
assignments it needs a choice. A group already registered with Team Tech Tools
keeps its original team, including when a late file is discovered.

A signed-in local manager with two teams chose the second team and loaded that
team's schedule. A subsequent Settings change routed a new recording to the new
team and kept a late file with its original recording in the database. Desktop
and mobile browser checks verified the picker layouts.

## 2026-12-02 — Recording publication survives a Team Tech Tools outage

Soccer Cam checkpoints the Team Tech Tools report for a registered recording
before marking the group ready for archiving. The checkpoint records both
uploaded video links, the original team and recording, and each view's
playback timing. The upload recovery poller resends it after restart or
sign-in. Team Tech Tools can keep the report for manual assignment if the
game could not be matched automatically.

Local regression tests cover a failed request after both uploads, a
signed-out upload, a restart after archiving, and a local save failure.
The retry sends the same recording and playback timing and reuses the saved
YouTube IDs. In a disposable local TTT stack, the API committed both views
and their distinct timelines, the response was dropped, and Soccer Cam
sent the same report after restart. The database retained one publication.
The live camera rehearsal remains pending.

## 2026-12-02 — Moment clip ownership and current footage

The worker saves the selected footage version with each moment clip job. A
changed source causes discovery to recheck the tag and calculate its bounds
against the replacement. Checkpoints with stale footage are released for
another render. A worker renews its render lease while cutting, uploading and
saving the result. The API accepts publication only from the current owner.

Local verification used generated footage and two API processes. Both workers
contended for one clip, the older attempt could not publish after a handoff,
and the new attempt used the replacement window. A provider file accepted
before a source change stays unattached in the app.

## 2026-12-02 — Moment clip retries preserve the registered clip

With the retry-aware API, the worker acknowledges a tag after it has saved the
clip task to disk. A restart reuses the clip ID and restores the existing job.
The worker checkpoints the result before sending the final status and resumes
that update with the same video ID after a connection failure.

Generated footage verified a lost registration response, a restored queue,
a lost final status response, and a single ready clip with 168 decoded frames.
Signed-in installs use the shared account session and wait for an API that
supports clip retries. Manual moment-tagging configurations can still use the
original pending-offset endpoint.

## 2026-11-30 — Ball detection accepts heatmap and post-NMS box models

The runtime selects the heatmap or box adapter from the ONNX tensors. Six-column
box models require declared row semantics from metadata or the box_format setting. Both accept a
decoded BGR frame, source index and timestamp, and emit the existing four-column
candidate rows. The heatmap adapter buffers consecutive field-band images. The
YOLO adapter merges overlapping RGB tiles and maps box centres and sizes back
to the original panorama.

A seven-frame lossless clip produces exactly the same heatmap artifact before
and after the change, including the empty sample. The box decoder has synthetic
coverage for tile offsets, panorama resizing, polygon filtering and cross-tile
suppression. Two synthetic ONNX models also returned the expected source-pixel
centre through CPU ONNX Runtime. Models without a selector use an in-field
confidence floor and a small proximity bonus. A missed sample breaks interpolation.

## 2026-11-30 — LICENSED BALL MODEL: one file, default for signed-in installs; detection cost measured

- **Detect -> select was broken on main.** `ball_detect` writes `candidates/2` (since the size
  change) but `ball_select` only accepted `candidates/1`, so the homegrown chain stopped at
  selection. Both are accepted now; a contract test feeds detect's own writer into select.
- **The selector ships inside the detector model.** `export_ball_detector --selector` embeds it
  in the ONNX metadata (read back byte-identical). With no `select_model_path`, `ball_select`
  uses the one from the model that made the candidates: from memory in the same run, or by
  licensing the same model version again on a restart from `ball_select` (a newer version is
  refused). Never written to disk. A local `select_model_path` / `model_path` always wins.
- **With fake entitlements, the stock preset requests `field_outline` and then
  `ball_detection`.** A run requires access to compatible models or local model paths,
  and field detection must produce a ten-point outline. Licence requests send the app
  version as `pipeline_version`.
- **Blob sizes no longer reach the selector by default** (`select_use_blob_size`, off). The
  selector was trained with size unknown (its size feature always 0); passing the detector's
  real sizes lowered ball containment in every depth band on the labelled games (measured by
  the camera-follow evaluation on 7 games). Selection now matches how it was validated.
- **Export tool fixed:** torch >= 2.9 defaults to the dynamo exporter (needs `onnxscript`, not a
  dependency); `export_ball_detector` now passes `dynamo=False`.
- **Verified on the GPU server** (export with the selector embedded -> `ball_detect` +
  `ball_select` through `run_pipeline_chain`, no `--selector-npz`) on a held-out 5-minute 8K
  segment (5,860 frames, stride 4 = 1,465 inferred frames). Track: 99.9% of frames have an
  estimate, all within 300 px of the field outline, no jumps over 150 px/frame. Against the
  segment's 42 human ball labels and the viewport benchmark it is on par with the July
  reference run on the same segment, with or without sizes (the difference on this one
  segment is a single far-ball event; too few labels to separate them). Rendered (plan_camera
  + render, 504 s on CPU at 960x540) and frames checked by eye: the view follows play, holds
  the ball on the centre spot during a stoppage. The view often shows a black area above the
  panorama's edge (renderer, unchanged here).
- **Detection cost (measured, same segment):**
  - GTX 1060 6 GB, CUDA: 0.7 inferred frames/s -> 36 min for 5 min of video (7.3x real time)
    -> ~11 h for a 90-minute game. Selection: 5 s.
  - CPU only (i5-7600K, 4 cores): 0.09 inferred frames/s (first 100 frames in 18.4 min) ->
    ~4.6 h per 5-minute segment -> ~80 h per game.
- **The Windows installer cannot use an NVIDIA GPU on a normal PC.** v0.5.14 ships
  onnxruntime-gpu's CUDA provider but none of the CUDA 12 runtime / cuDNN 9 DLLs it loads, and
  no DirectML. On the GPU server the CUDA provider failed to load the same way until torch's
  bundled DLLs were put on PATH. So unless CUDA 12 + cuDNN 9 are installed separately, every
  install (NVIDIA, integrated GPU, no GPU) runs detection on CPU. Not fixed here.

## 2026-11-30 — UPLOAD REPORT: both uploaded videos are reported

- **Two uploads per game.** `YoutubeUploadTask` uploads two videos of each game:
  - the processed (ball-following) `<slug>.mp4`;
  - the trimmed full-field `<slug>-raw.mp4`.
- **Before:** only the processed one was reported through the recordings sink (`published`). A
  recording that was never processed reported nothing.
- **Now:** the task keeps both ids (`youtube_video_id`, `raw_youtube_video_id`), including ids
  already on YouTube from an earlier attempt. `UploadProcessor` reports both in one
  `published(group_dir, video_url, recorded_at, full_field_video_url=...)` call. The full-field
  video is reported on its own when there is no processed one.
- **TTT sink:** sends `full_field_video_url` with `auto-match-video`, plus `recording_group_dir`
  (the folder name its files were registered under), so both videos are linked to that
  recording.
- **Compatibility:**
  - When both videos are reported, a receiver that doesn't know `full_field_video_url` ignores it
    and attaches only the processed video, as before.
  - A full-field-only report (no processed video) needs a receiver that knows the field. An older
    one rejects it (the sink logs a warning), and that recording reported nothing before this
    change either. Its full-field URL is deliberately not sent as `video_url`, which would mark it
    as the processed video.
- **Relative group folders:** the upload reports now resolve the group folder against the storage
  path, as the archive hand-off already did. Before, only the Windows service (which runs from the
  storage folder) reported uploads. Under `run.py` or Docker, the start time read as None and
  nothing was published.
- **Upload step link:** the upload step's video link falls back to the full-field video when there
  is no processed one.

## 2026-11-30 — DASHBOARD: restart from a step, retry a failed recording

- **Restart from a step on the dashboard.** Each recording in the games table has a restart form: pick the point to run again from (download, combine, trim, a processing step, upload) and, for a processing step, an optional provider preset ("Keep current settings" by default). `POST /recordings/{name}/restart`; same name check and "already running" refusal as Reprocess; an unknown step or preset is a 400.
- **Retry from failed step.** A recording that stopped on an error (`pipeline_failed`, `combine_failed`, `trim_failed`) gets a button that runs it again from the step that failed (for processing, the first step the pipeline manifest marks failed).
- **Per-step status.** The status column shows one badge per processing step from the recording's `pipeline_state.json`, with the first failed step's error under it.
- **Reprocess on a failed or cancelled run now works.** The route only rolled back `pipeline_complete`, `ball_tracking_complete`, `complete` and `failed`, but a failed run is `pipeline_failed` and a cancelled one `pipeline_cancelled`, so pressing Reprocess on them wrote the request and never re-queued the recording. Both are re-queued now (`failed` is kept for recordings from older releases).
- **One restart implementation.** The restart logic moved from the remote-request processor into `video_grouper/pipeline/reprocess.py` (`apply_restart`, `invalidate_pipeline_from`, `nudge_to_reprocess`, `validate_preset`, `write_group_status`); the processor and the dashboard both call it. A preset is now validated before anything is reset.
- **Not done:** restarting from download still re-runs combine from the files on disk; it does not fetch from the camera again (TODO in `apply_restart`). The dashboard reloads every 10 s, which can reset the form's choices mid-selection (the Reprocess form has the same behaviour).
- **Verified:** unit tests (`tests/test_pipeline_restart.py`, `tests/web/test_auth_server.py`); not yet tried on a real recording.

## 2026-11-29 (evening) — FIRMWARE: the full custom build, one command; 35 Mbps while recording; build 4931 on the camera

- **One builder, one pak.** `builds/build_soccercam.sh` now runs the encoder layer itself. The pak
  has everything: download unlock, home/away recording with rollover, power-cut recovery, seam
  calibration, picture regions (nothing until configured), field bands (off), and the new
  `S39_Bitrate`.
- **35 Mbps while recording, by itself** (`S39_Bitrate`). The camera's own rate at home. A file on
  the card changes it (21 to 45 Mbps) or switches it off; no reflash.
- **Why 35 (EXP-ENC-15).** Two-minute recordings are complete up to 45 Mbps. Over 88 minutes with
  the one-minute rollover: 45 lost 9 single frames in 24 minutes, 40 lost 5 in 8, 35 lost 2 in
  34.5, 30 none in 8. **No rate, the camera's own included, records for long with no frame
  missing**; at 35 the loss is no higher than the camera's own, at 40 and 45 about three times
  higher.
- **The camera's application resets the rate by itself** (once in 88 minutes, probably a
  day/night switch). The script checks every 20 s and sets it again.
- **Two fixes to the recording daemon.** After deleting a home recording it removed the day's
  folder, and the camera's recorder then wrote nothing until a reboot: fixed. `home_macs.txt` on
  the card now adds to the built-in home routers instead of replacing them, so a bad file can no
  longer make the camera record at home; a replaced router is one line in that file.
- **Running the script on the camera before building it in found two faults the offline test had
  passed** (stray carriage returns in the kernel's table; the table lags a write by a moment).
- **Verified on the camera after the flash:** all of the above except the script being driven by
  the real recording daemon on 4931 itself (not possible at home any more; done on 4928 with the
  same file, and on 4931 with a stand-in signal).
- **Not shown:** anything on a game. Whether 35 Mbps helps the far side; what the rate is on a
  pitch with the quantiser floor at 25; the field bands at a real pitch.
- **Camera left:** build 4931, at home, not recording, encoder at the application's values.

## 2026-11-29 (later) — BITRATE: the main stream runs above the cap with no app patch; clean to 35 Mbps

- **Controlled run above 20.97 Mbps (EXP-ENC-14, Mark's go-ahead, nothing flashed).** The kernel's
  `setevbr` command delivered exactly the rate asked at 26.2, 30 and 35 Mbps: full 20 fps, every
  frame, no kernel drop messages. At 40 Mbps frames start to go missing on the live stream; at 50
  it collapses to 13 fps.
- **The recorder keeps up at 30 Mbps.** A two-minute recording at home (bounded, under the
  override helper, Mark's explicit OK): 30.03 Mbps, 20.00 fps, no gaps, decodes cleanly. Starting
  and stopping recording does not reset the rate control.
- **The QP floor moves** (stock 25; ran at 13–18 with it set to 8).
- **So the risky app patch is not needed to get more bitrate.** The next step is a root-filesystem
  script that issues the command when recording starts. Not built; needs Mark's go and a flash.
- **Not shown:** anything on a game (the scene was a still room forced to demand bits); more than
  two minutes; the recorder above 30; segment rollover at the higher rate; whether the app puts
  its own rate control back mid-game.
- **Camera left:** build 4928, rate control back to the app's own values and verified, not
  recording, override released, test clips removed by the recording daemon.

## 2026-11-29 — DEVICE LINK: the heartbeat reports whether each camera was reached

- **Before:** every heartbeat sent `camera-status "online"` for every camera without contacting
  it, so an unplugged camera was reported online.
- **Now:** for each camera this install polls, the heartbeat sends `status` and `reachable`. Both
  are the result of the camera poller's own availability check, so there is no extra camera call
  and no extra API session.
- **No timestamp is sent.** The receiving end times each report by its own clock, because this
  computer's clock can be wrong.
- **A camera this install doesn't poll gets no report at all.** That covers a camera polled by
  another computer, and one not yet polled since start-up.
- **Unreachable is not a fault.** Away from home, at a game, the camera runs on its battery with no
  network.

## 2026-11-29 — CAMERA FIRMWARE: one builder, the root shell is opt-in, the hook's snapshot leaves the SD card

- **One recommended builder: `reolink-duo3-tweaks/builds/build_soccercam.sh`** (Mark: seam
  calibration should be part of the custom firmware, not a separate build). It is the old
  `build_stitchcal.sh`, renamed: download unlock, bitrate cap, free-space reserve, home/away
  recording with rollover, power-cut recovery, seam calibration, and the two closing checks (boot
  chain identical to stock; must not record at home). The narrower builders are kept and marked
  as the steps it was built from. `docs/PATCHING_GUIDE.md` now has one path.
- **No remote shell unless asked for.** Until now that builder always installed a root shell on
  tcp/2323 with no login on every interface; the camera's builds 4921–4926 all have it. Now:
  `SOCCERCAM_ROOTSHELL=none` (default), `recovery` (listens on 192.168.0.3 only, the address the
  camera keeps when its application will not start) or `lan` (the old behaviour, for a camera
  under development; `camsh.py` needs it). Anything else is refused.
- **The hook's snapshot is no longer on the SD card.** `S38_FieldRoi` kept its latest snapshot in
  `/mnt/sda/soccercam/`, which the download unlock serves to anyone on the network with no login.
  It now works in `/tmp`, deletes the snapshot as soon as the detector has read it, and removes
  the old copies at boot. Its log stays on the card (row numbers, no pictures).
- **Checked without hardware:** built with the 4921 pak's own arguments and the `lan` shell, the
  new builder's output matches 4921 file for file except the shell script, the manifest and
  `recover_mp4` (same source and compiler; the fetched Helix revision differs or was never
  recorded). Default build: no shell script, nothing that starts `tcpsvd`. Both closing checks
  pass in every mode. Hook test: 68 checks.
- **Build 4928 flashed (Mark's go-ahead) and is what the camera runs:** the new builder's base plus
  the ROI/QP layer, development shell. `build.txt` says `variant=soccercam`,
  `rootshell=lan(0.0.0.0:2323)`; daemons match the source; seam-calibration hook ran with nothing
  to apply; not recording; rate control normal. Before the flash the rebuilt `recover_mp4` passed
  `verify/test_recover_mp4.sh` on a recording from this camera (byte-exact, audio bit-identical),
  and both daemons passed under the camera's own shell. On the camera the hook kept its snapshot
  in `/tmp` (0.8 MB of 5 MB), left nothing on the card and nothing behind, refused the room five
  times and left the encoder at stock. My earlier test files, two of them pictures of the room,
  are removed from the card.
- **`/tmp` on the camera is 5 MB.** Snapshots at home are 0.8–1.4 MB; a detailed outdoor scene may
  be several times that. One that does not fit is a failed look, which leaves the encoder at
  stock. Not yet seen at a pitch.
- **Build 4930 is built and not flashed:** the same with the recovery-only shell. Flashing it
  closes the open root shell; the cost is that nothing can be written to the card remotely, so
  the hook could only be switched on by pulling the card or reflashing. Mark's call.
- **Still needs hardware:** that a recovery-shell or shell-free build leaves 2323 closed on the
  LAN, and that the recovery shell answers on 192.168.0.3 when the application is down.
- **Known and NOT changed here (Mark has not decided):** every recommended build serves the SD
  card's files, recordings included, without a login; and bakes the camera's admin name and
  password into the pak in plain text. Both are now stated in the guide. Also: the firmware rule
  "never patch the `device` binary" and the download unlock, which is such a patch, disagree.
- **Camera left:** build 4928, hook off, bands off, not recording, encoder 20480 kbps / `gop=2`.
  On the card since 2026-11-28 there is a one-minute recording nobody asked for: the camera had
  power and no network, which it treats as away.

## 2026-11-28 (evening) — FAR-FIELD BITS: build 4926 is on the camera; the hook's two gaps are closed; it is OFF until Mark switches it on

- **Build 4926 flashed (Mark: "get this camera running the latest") and is what the camera runs.** It
  carries every review fix that 4925 lacked, plus the two below. `build.txt` names it, both daemons
  have the md5 of the source and are running, clean `dmesg`, not recording, encoder at its normal
  rate. Record: `reolink-duo3-tweaks/builds/BUILD_LOG.md`, EXP-ENC-13.
- **The detector's false accept is closed (EXP-ENC-13).** A third check: the frame is run again
  moved down 180 rows, and the far line must move with it. Real pitches do (0.53–1.59 of the
  shift on 72 frames from all 24 recorded 2026 games); a blank frame, sky, a room or a TV across
  a room do not (0.00–0.38). The line is 0.45. **72 of 72 game frames accepted, 10 of 10
  non-pitches refused.**
- **"Require a stronger colour" was the wrong fix, and the colour rule already in force was
  refusing real pitches**: sun-bleached artificial turf (all three frames from the Hilton stadium)
  and grass under a low sun. The "middle must be a colour" requirement is removed; the
  one-surface check stays. The 46–118 "measured spread" in EXP-ENC-12 came from five games and
  did not hold on 24.
- **The hook keeps looking while the recording runs.** 180 s after bands go in, then every 900 s
  (`relook_secs`). Field where the bands are: nothing changes. Field elsewhere: new bands as soon
  as one more look agrees (the old ones stay until then). A look that tells nothing: once is
  ignored, twice running takes the bands off. With no bands it tries again every 300 s, so a
  camera put up late still gets them. It also refuses a detector that does not match the
  checksums beside it (`bin/fieldroi.md5`) and kills one that hangs. 65 offline checks, also
  under the camera's own shell.
- **On the camera:**
  - new detector on the card (md5 `dbe026cf…`): accepts a Lakefront game frame (same rows and
    follow as on the PC) and a Hilton turf frame (158 s, follow 0.53, 92 MB still available);
  - the hook, manual trigger, looking at the TV showing a dark navy web page — the scene 4925
    installed bands for: five looks, all refused (0.00–0.07), encoder left at stock;
  - with the pitch clip on the TV, where 4925 installed bands in 166 s: refused (0.34–0.39);
  - **the margin is thin.** The same web page scored 0.34–0.38 in a second session. Highest
    non-pitch seen: 0.39. Line: 0.45. Weakest real pitch: 0.53 (Hilton turf; everywhere else
    0.78+). One look near the line means little; the hook rests on two agreeing looks plus the
    re-looks. Widening the margin is the next piece of detector work;
  - the window daemon: a `roi.conf` with no final newline applies all three bands, a leading zero
    is rejected and the daemon survives, every clear is confirmed by the kernel's echo.
- **Not shown on hardware: the hook's yes.** Nothing the camera can see at home is accepted any
  more, so installing bands and the re-look have run only in the offline tests (and the install
  step, unchanged, on 4925). An accepted frame now takes two passes of the network, about 160 s.
- **Camera left:** build 4926, hook off (no `fieldroi.conf`; the baked default is `auto=0`), bands
  off, not recording, encoder 20480 kbps / `gop=2` with rate control at 20.97 Mbps. Still at
  192.168.86.22. The TV clip is stopped.
- **Mark's call — switching the hook on for a game:** copy
  `runtime/roiqp/fieldroi.conf.example` to `/mnt/sda/soccercam/fieldroi.conf` (it has `auto=1`).
  What that risks is in the file's header. Still unmeasured: the detector on the camera's own
  snapshot of a real pitch; a snapshot taken while the camera records (it does not record at
  home); what the bands do to a real recording.
- **Found by reading, not fixed, outside this work:** in `S99_NetState` v3, when a rollover
  cannot turn recording back on after five tries it sets `NEXT_POLL=0` "to re-assert", but
  `check_state` only acts when the state changes and `LAST_STATE` is still `away`, so nothing is
  re-sent until the next rollover (60 s by default). One line (`LAST_STATE=""`) would fix it; it
  lives in the base build and touches recording, so it wants its own change and a test at a field.
- **Next:** (0) Mark: hook on or off for the next game; (1) a real pitch — the dome is the winter
  option; (2) fix `apply_optimal_settings` (`gop=40` is rejected whole; send 2);
  (3) a controlled run above 20.97 Mbps.


## 2026-11-28 — FAR-FIELD BITS: build 4925 is on the camera; ten windows and field bands work; the game-start hook is built but NOT ready (off)

*Superseded the same evening by the section above: the camera now runs 4926, which carries the
fixes this section lists as "source ahead of the camera".*

Three builds were flashed in this part of the day, 4923, then 4924, then 4925. The
bullets are in the order things happened.

- **Build 4923 flashed (Mark's go-ahead); superseded the same day.** Pre-flight 20/20, `build.txt`
  named it, all processes up, clean `dmesg`, the 4922 daemon-logging defect is gone. Record:
  `reolink-duo3-tweaks/builds/BUILD_LOG.md`, EXP-ENC-09.
- **On the real kernel:** windows on separate indexes hold independently (shown in the picture);
  out-of-range indexes are refused and nothing crashes; **where two windows overlap the lower index
  wins**, so a staircase must put the most specific window on the lowest index.
- **A far-band window is the lever that transfers.** Far band -12 took the far band from QP ~36 to
  ~28 (the unstarved level) at the same bitrate; a window over the whole pitch gained ~1 QP because
  in the TV scene the pitch already had nearly all the bits.
- **The far-ball count was rerun with the clip fullscreen and did not give a usable number** (the
  count cannot tell a moving ball from a stale copy; details and the caveat it puts on EXP-ENC-08's
  percentages are in EXP-ENC-09).
- **Camera left:** build 4925, not recording (`GetRecV20 enable=0`, no override flag, newest file
  2026-08-22), image settings identical to the saved start state, encoder 20480 kbps / `gop=2` with
  the kernel's rate control confirmed back at 20.97 Mbps, all ROI windows cleared, `roi.conf`
  `enable=0`. Still at 192.168.86.22.
- **Build 4924 flashed (Mark's go-ahead); superseded the same day by 4925:** 4923 plus a daemon that takes
  `winN=x,y,w,h,qp` lines for up to ten windows, refuses them on a single-window build, and
  reverts to stock when the kernel's echo does not match. `verify/test_roiqp_daemon.sh`, 27 checks,
  is a build gate. Against 4923 only the daemon and the manifest differ. On the camera a three-band
  `roi.conf` was applied with matching kernel echoes, a bad config reverted everything, and
  `enable=0` cleared all ten (BUILD_LOG). Left with `enable=0`.
- **`fieldroi --bands F,M,N` is done and on the camera's SD card.** It writes three full-width
  windows, far band on window 0. `verify/test_fieldroi.sh` passes with new checks (bands tile the
  one-window rows; the daemon's own parser accepts them on a ten-window build and refuses them on
  a one-window build). On the camera it read a real game frame and the daemon applied the three
  bands (EXP-ENC-10).
- **Grading chosen on game footage: `--bands -10,-6,-3`** (EXP-ENC-10, x265 proxy at the camera's
  bitrate): far band +4.7 dB, mid field +2.2 dB, near field unchanged, foreground −2.6 dB. One
  rectangle at −6 gives +1.7 to +2.0 dB everywhere on the field instead. Those figures are for
  bands drawn at the field's own rows; `fieldroi` pads 200 rows above and below, so the bands it
  writes are wider (the −10 band was 464 rows on the camera against 320 measured) and their
  effect has not been measured.
- **The detector's colour check is adaptive now (Mark: no manual bypass; sample the middle of the
  field).** It reads the field's colour from the middle of the claimed field, so the blue indoor
  dome is accepted (0.75 against a 0.60 line) and grey, black and black-and-white frames are
  refused; `--min-green` is gone. On the camera's card and run there on the dome frame
  (EXP-ENC-11). It does NOT catch a misplaced outline outdoors, and it accepts a TV showing a
  pitch. The hook's two-look agreement check (next bullets) does not catch those either: two
  looks at a still scene agree by construction.
- **Indoor option for a winter test:** the dome game ran at 12.5 Mbps and QP 31–33, under the cap
  (outdoor games: at the cap, QP 34–35), on a full-size pitch with the same framing.
- **Build 4925 flashed (Mark's go-ahead) and is what the camera runs: the game-start hook.** `S38_FieldRoi`, off by
  default. With `auto=1` it waits 60 s after recording starts (Mark: the camera may not be fully
  extended or lined up), then installs the bands only when two detections in a row agree within 96
  rows (measured jitter on a fixed camera: 30 rows look to look, EXP-ENC-12); otherwise stock.
  26-check test, a build gate. Against 4924 only the hook, its default config and the manifest differ.
- **Hook run on the camera (manual trigger): the mechanics work, and it accepted a non-field.** Two
  looks agreed and bands were installed in 180 s — while the camera was looking at a TV showing a
  dark navy web page. Outline found + one dominant colour + two looks agree = "a still scene of one
  colour", not "a pitch". The case that matters at a game: camera left still, pointing elsewhere,
  for three minutes after the settle wait, then put up. Nothing re-checks after install. NOT FIXED.
  With a pitch on the TV it found the field and installed bands in 166 s; with the picture moved
  after look 1 it refused the later looks and left the encoder at stock.
  Camera left with `auto=0`, bands off.
- **Next:** (0) decide the hook's missing check (re-look after install; stronger colour line from
  the 23 archived games);
  (1) a live game or a real pitch: `fieldroi` on the camera's own snapshot, then the
  bands' effect in the recording — neither has been measured outdoors;
  (2) fix `apply_optimal_settings` (`gop=40` is rejected whole; send 2);
  (3) a controlled run above 20.97 Mbps.
- **Trap, learned the hard way (EXP-ENC-09):** after a `setevbr` debug write, re-sending the same
  `SetEnc` does NOT restore rate control. Change `bitRate` to another allowed value (3072…10240)
  and back to 20480, then check `/proc/vencrc/info` reads `bitrate(gop) 41943040`.
- **Reviewed before merge (four independent reviews, 2026-11-28). THE SOURCE IS NOW AHEAD OF THE
  CAMERA.** No review found a reason not to merge; they found defects, fixed in source and covered
  by tests, that the camera's build 4925 (built at `5759851`) still has:
  - `S37_RoiQp` on 4925: a `roi.conf` whose last line has no newline loses that line in silence
    (a last `winN=` is not applied; a last `enable=0` is not obeyed); a number with a leading
    zero (`0890`) stops the daemon dead with its windows still on; a clear the kernel did not
    confirm was believed. **Until 4926: end a hand-written `roi.conf` with a newline, no leading
    zeros, and read `roi.log` after changing it.**
  - `S38_FieldRoi` on 4925: bands it installed stay on if the hook is switched off or its
    settings are rejected mid-game; it can act on the previous boot's "recording ENABLED" line;
    a `fieldroi.now` left while the hook is off fires when it is switched on.
  - `fieldroi` on the SD card (md5 `e9a540ff…`) predates: strict option values (`--min-score 0`
    switched the keypoint check off), a check that damaged picture data is refused, a size cap,
    and exit 4 when the config cannot be written. The rebuilt binary (md5 `4083bd27…`) is in
    `builds/out/fieldroi/` and gives the same rows on all 18 EXP-ENC-12 frames. Not pushed.
  - The builder now runs the kernel-handler test and the CRC check as gates and removes a stale
    output pak first. Run end to end to a scratch pak (thrown away): gates pass, and refuse
    when they should. No 4926 pak exists yet.
  None of this is live on the camera as left (hook off, bands off). **The next pak, 4926, carries
  it; flashing is Mark's call.** Found and NOT fixed: the detector accepts any still frame of one
  non-grey colour (flat green, sky) — pinned in `test_fieldroi.sh` as KNOWN GAP, and the reason
  the hook stays off; the weights file has no checksum; nothing times out a hung detector; and,
  outside this work and by reading only, `S99_NetState` v3's re-assert after "ON FAILED 5x"
  looks like it does nothing until the next rollover.
- **TTT hand-off done (Mark's go-ahead):** the camera checklist ran; results are in PR #163
  (`CAMERA_CHECKLIST.md`). A `guest` account can list and download recordings; the throwaway
  `sc_probe` account is deleted. Found: `ReolinkCamera.get_device_info()` returns no MAC on this
  camera (`GetLocalLink` has it), so device-link registration sends none. Fixed since in PR #164.


## 2026-11-27 — FAR-FIELD BITS: a third of the stream is keyframes; ROI pak built; first camera session that evening

*The bullets down to "Decided" were written offline, before the camera was connected. Where the
camera later said otherwise it is noted in brackets; the evening session is the "ON THE CAMERA"
bullet, and the 2026-11-28 section above is the current state.*

- Goal (Mark): less blockiness in the far field. Camera was disconnected this session, so this is
  the offline half. Record: `reolink-duo3-tweaks/docs/FAR_FIELD_BITS.md`; EXP-ENC-01.
- **Measured on two archived away games** (Lakefront 06-10, Niagara Falls 07-12, full 5-min
  segments): the main stream sits AT the cap (20.6–20.7 Mbps), a keyframe arrives every 20 frames,
  and **keyframes take 34–39 % of all bits**. Far-field detail drops 15 % across each 1 s keyframe
  cycle (near field: 6 %).
- **New first lever, no flash:** `gop=2` (the API allows 1–2; we run 1). Upper bound +26–32 % bits
  for the frames between keyframes. Untested. [Tested that evening: `gop=2` works and the camera
  is left on it; no QP gain visible on a TV scene, EXP-ENC-07.]
- **ROI lever staged:** build `4922` = 4921 + the `setroi` `.ko` fix + `S37_RoiQp`, default
  DISABLED (daemon writes nothing to `/proc` while disabled). All gates pass. Not flashed.
  [Flashed that evening.]
- **Trap recorded before it bites:** an indoor scene encodes at ~1.2 Mbps against a 20 Mbps cap, so
  any bit-moving A/B at home reads as "no effect" unless the scene is made rate-limited first. The
  test order in `FAR_FIELD_BITS.md` starts with that check.
- **Open, found in passing:** `ReolinkCamera.apply_optimal_settings` sends `gop=40`; the camera
  reports the range as 1–2. Unverified what the camera does with it. [It rejects the whole
  `SetEnc`, EXP-ENC-07.]
- **Where the bits go (EXP-ENC-02/03, x265 proxy, one clip):** stream runs at QP 34–35; the field
  polygon gets ~36 % of the bits, the foreground below the near touchline ~48 %. A uniform six-QP
  gain needs 31–41 Mbps; the far band alone needs <1.5 Mbps. One full-width ROI window on the
  field's rows should take the field to ~60 % of the bits.
- **The window must be per game** (far row 110–543, near row 1283–2154 across 23 games), and the
  camera records unattended, so: **`fieldroi/`** — the field-outline model as one dependency-free C
  file, static aarch64, parity-checked against onnxruntime (EXP-ENC-04). Never run on the camera;
  cannot fetch a frame there yet. [Both done since: it runs on the camera and the hook fetches
  the snapshot.]
- **20.5 Mbps ceiling fully mapped (EXP-ENC-05/06):** `device` provisions the main path's
  `PATH_CONFIG` at exactly 20,971,520 bps (two instructions) and its own HDAL validator rejects any
  rate-control bitrate above that (`cmp`/`b.ls` at `5c1a50`). The kernel has no check, so the
  `setcbr` debug command can exceed it with no flash. No patch built. [The mode is EVBR, so the
  command is `setevbr`; an uncontrolled write ran at 29.7 Mbps, EXP-ENC-07.]
- **`setroi` has three defects, not one.** Build `4922` fixes the QP parse. Build `4923`
  (`ROIQP_MULTIWIN=1`) also makes all ten windows addressable and range-checks the index, which
  otherwise crashes the kernel on a large value. `verify/test_setroi_patch.sh` executes the real
  handler from a built pak under qemu: it reproduces the bug on 4921 and passes 20/20 on 4923.
  Flash 4922 first.
- **Also found:** `/proc/hdal/venc/cmd` has `setcbr`/`setvbr`/`setevbr` taking GOP, min/max QP and
  byte rate — untested, no flash needed. The SoC is NT98539 (NS02302), not NT9856x/NT98530.
- **Full firmware replacement assessed and not pursued:** no open-firmware path for this SoC; an
  app replacement is 12–25 weeks (agent's estimate) and does not lift the hardware limits.
- **Decided (Mark: "you decide"):** no `device` bitrate patch until `setcbr` shows more bitrate
  helps; no SD auto-run hook in 4922; flash 4922 then 4923.
- **ON THE CAMERA, 2026-11-27 evening (EXP-ENC-07/08). Build 4922 is flashed and is what the
  camera runs.** The ROI window works: pixels, negative = better, the rate controller compensates.
  With the stream starved to a fixed bitrate, a window took synthetic far-ball detections from ~10 %
  of an unstarved reference to ~58 % (direction only: the count cannot tell a moving ball from a
  stale copy, EXP-ENC-09), and on real footage moved +3–13 % detail inside and −8 %
  outside. `fieldroi` runs on the camera (79–82 s, ~23 MB) and the snapshot → detector →
  `roi.conf` → daemon chain works with no hands. The kernel encodes at 30 Mbps when unbounded.
  Rate control is EVBR; the debug commands take FrameRate in thousandths.
- **Session stopped 2026-11-27 ~22:15 local; camera left as found, apart from the firmware.**
  Build 4922. Image settings restored field-for-field to the values saved at the start (exposure
  Auto), encoder at 20480 kbps / `gop=2`, ROI window off (`roi.conf` has `enable=0`). Not recording:
  `GetRecV20 enable=0`, netstate `home`, no override flag, newest file on the card is from
  2026-08-22. Left on the card: `fieldroi` + weights in `/mnt/sda/soccercam/bin/`, plus `snap.jpg`,
  `roi.conf`, `roi.log` and test outputs in `/mnt/sda/soccercam/`. The camera is at 192.168.86.22;
  `shared_data/config.ini` still says .200.
- **Not done:** a rerun of the ball test with the clip at full 4K size (the TV left the PC's
  picture and the clip server was stopped for memory); the 4923 flash; the TTT hand-off's
  `sc_probe` account test (both waiting on Mark's yes).
- **Next:** (1) flash 4923 (ten windows; rebuilt with the daemon logging fix) — Mark's call;
  (2) fix `apply_optimal_settings` (`gop=40` is rejected whole by the camera; send 2);
  (3) `fieldroi` on a real pitch — the grass check and the near-edge error are untested there;
  (4) decide how the detector is triggered at an unattended game (auto-run hook);
  (5) a controlled run above 20.97 Mbps with `setevbr … FrameRate=20000`.
- **(superseded) READY for the camera.** Runbook: `FAR_FIELD_BITS.md` "To test on the camera", phases A–E
  (read-only baseline → no-flash levers → detector by hand → flash 4922 → flash 4923). Local
  `camera.env`, `builds/out/fieldroi/` and both paks are in place. Needs from Mark: the camera on
  the LAN, pointed at a busy scene.

## 2026-08-17 — NON-UNIFORM CAMERA WARP: assessed, DECLINED for image quality; the mesh READ is the win

- Design doc: `training/docs/NONUNIFORM_WARP_DESIGN.md` (branch `design/nonuniform-warp-impact`).
  Question: now that the Duo 3's 257×257 VPE warp mesh can be read/written at runtime, should we
  resample the panorama non-uniformly to buy far-ball detail ahead of the 20 Mbps encoder ceiling?
- **Answer: no.** Decoded the archived factory mesh (`F:\archive\duo3_stitch\dumps\lut\lut_vpe0.bin`;
  parse validated against the ranges in `reolink-duo3-tweaks/vpe/README.md`). Horizontal
  source-sampling rate over the field band is **0.63–1.04 src px per dst px** — i.e. the far field
  is **already upsampled**, and **≤4%** additional real sensor detail exists anywhere. Magnification
  beyond that is interpolation. The far ball is ~4 px because of distance and lens, not the mesh.
- **The proposal's geometric premise is inverted.** On a sideline mount the far touchline occupies
  only the CENTRE ~42% of the panorama (measured on Irondequoit's confirmed polygon: far line
  x 2163–5416, near line x 30–7380; and `world_geometry.py:115-117` enforces far_w < near_w for
  every accepted polygon). The hardest ball (4.0 px) sits at the **seam**, not the edges. The
  demonstrated symmetric mesh magnifies the near corners and moves the frame's worst ball only
  **+10%** (magnification-vs-need correlation r = +0.11).
- **New, load-bearing finding for the open ONE BUG CLASS:** the factory mesh is already strongly
  non-uniform (**1.65× horizontal magnification swing**, symmetric bow) and already **anisotropic**
  (source circle renders 0.88:1 to 1.52:1, a **1.72× aspect swing**). The renderer assumes the
  opposite (`cylindrical_view.py:4-5`, `render_src_hfov_deg = 180.0`), and `world_geometry` fits a
  planar homography over it whose reprojection gate is documented as catastrophe-only. This is a
  live, unmodelled, position-dependent geometry error TODAY and a candidate mechanism for the
  ±35% wavy expectation field. **Recommended next: correlate the measured sampling bow against the
  cached Phase 2 per-position ratio field (`F:\archive\geodet_phase2`) — zero GPU, zero clicks.**
- Encoder-side benefit (more pixels on the far ball before quantisation) is the one surviving
  mechanism, but `firmware/encoder-roi-qp-per-game` (`9b31622`) targets it directly with no
  geometry change. Prefer it. No camera writes were made; camera access was read-only.

## 2026-07-24 (overnight) — VIRTUAL OPERATOR arc OPENED; geodet MERGED to main; W1 scoreboard is the first artifact

- **ARC KICKOFF (Mark's brief 07-24 + approved plan):** the goal — "broadcast-quality ball
  tracking that matches the reference model near/mid and beats it far" — is bindingly about WHERE THE
  VIEWPORT LOOKS (DECISIONS (k)): a virtual camera operator. The detector arc stays CLOSED.
  Workstreams: W1 goal scoreboard + oracle-replay headroom ladder (A/B/C/D) → W2 stoppage-HOLD
  (task #20) → W3 loss discipline (miss-cost sweep + never-pan-on-coast policy) → W4 far-play
  framing (consumes task #19 ray-geometry) → W5 operator-imitation parameter fit. Parallel GPU
  lane: task #21 Dahua-refresh (may TRAIN, may NOT promote before the W1 table lands on the
  current champion — no-straddle rule).
- **git:** `feat/geometry-conditioned-detector` MERGED to main (`75cb434`) under the hard gate:
  referee hashes `4a0d63e (now 3b6dee6)` (compose_verdict rule-set) + `ac1f42c (now c7c327e)` (statistical referee v3) both
  reachable from main and still cited in DECISIONS; CURRENT STATE and CLAUDE.md rule 8 intact;
  ruff + mypy + 1756 unit tests green. Conflict stance recorded in the merge commit. Closed
  branches (geodet, `exp/detector-diff-encoding`, `experiment/wind-noise-reduction`) are never
  resumed. New worktree `soccer-cam-operator-w1` on `feat/operator-w1-scoreboard`.
- **Standing rules for the arc (Mark, 07-24):** (1) the W1 table is the FIRST artifact — no
  workstream builds before it exists. (2) Lookahead is PRICED before built (W1 Run D; the
  EXP-BALL-40 autopsy: v1 died on an untrustworthy interpolation target + an unstudied window
  + a pre-referee instrument; today's tracker is already globally non-causal, so the windowed
  re-decision build is PLANNER-side). (3) "Match/beat the reference model" is defined empirically: the reference model's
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
  **Promotion gate = product VIEWPORT vs the app's framing** (frozen GT v1 viewport sets, match-or-beat +
  no swing regression; same comparison on the held-out Dahua game) — detector recall numbers are
  diagnostics only (Mark 07-22).
- **Phase 0b audit (07-22): human Dahua labels ≈ ZERO** (reolink 4,227 clicks/74 sets + ~1,613 in
  legacy-named reolink sets; dahua 4 clicks). → Dahua training labels = **labels from a reference model** (Mark's
  call). **39/47 confirmed-polygon Dahua games have
  the app's `*.mp4.jsonl` sidecar** (mostly ~60–550k lines each, two thin outliers; the audit counted these lines as detections, but
  the sidecar is the app's camera framing, not ball detections — EXP-BALL-18). **Aerial labels: NONE exist**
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
- **Whole-game windy Fairport vs the app's framing** (hn2 dump replay, 82 reachable GT): OUR 0.683 R15m /
  1.3 m median vs the app viewport 0.050 / 47 m. Wind breaks the app's framing far harder than our viewport.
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
crops_reolink IN PLACE (-480 GT-guarded negs, +782 hn5 negs) — df3/sig30b/ph1 all trained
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
  resume, export, eval_detector, dump_game_candidates, mine_hard_negatives (tool since removed). `--input-encoding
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
- Fix (d769ae1): pano az/el footprint from the SOURCE BORDER under the leveling rotation (∪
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
  reference-tier 75/75 = 1.000 for both), adjudicated-window camera centers differ median 4 px**;
  divergence exists only in unmeasured dead-ball stretches (expected — features normalize over the
  dump scope: full game vs one segment). Rendered frame vision-checked. The shipped chain
  reproduces champion viewport quality.
- Server venv note: onnxruntime → onnxruntime-directml 1.24.4 (uv pip, ad-hoc — declare properly
  when the runtime deps are formalized); `create_session` provider chain is CUDA → DML → CPU.

## 2026-07-10 — PRODUCTION renderer shipped + parity-PROVEN (23ab872)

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

- Dumb-renderer split (Mark): planner owns ALL camera intelligence (broadcast-calibrated aesthetics,
  minus the render branch's defensive input-cleaning our track obsoletes); renderer will execute
  {center_px, hfov_deg} with feasibility clamps only. `camera_planner.py` + `plan_camera_path.py`.
- **The PLANNED camera scores as well as the raw track — cinematography cost ~zero:** Spc human-tier
  .834 fixed-ellipse / .815 planned-view (n=1,261, now every label, not just grid-adjacent; 17-19
  loss windows); Iron .609/.572 (n=573; 9-12 windows). Planner smoothing + coasted upsampling absorb
  grid jitter; failure geography unchanged. Architecture validated end-to-end as pure data.
- Next: dumb render driver (cylindrical primitives from the render branch worktree, clamps only) ->
  first clips on the calibrated windows -> vertical-stack vs the app's existing Spencerport render.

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
- **Best-of viewport benchmark live** (`build_viewport_benchmark` + `replay_fullgame --benchmark`; the builder and the `--benchmark` option
  have since been removed;
  Mark's design): tier-A human labels + tier-B labels from a reference model (calibrated
  .94-1.00, EXP-BALL-33); benchmarks + per-game scorecards across all 17 games; hybrid verdict:
  static_w=2 free win, alpha rejected (doubles teleports).
- Instrument calibration (EXP-BALL-33), physics transitions (EXP-BALL-32: teleports 1328→18),
  aerial bridge/ballistic cone (EXP-BALL-30/31) all landed 07-06/07.
- **Next:** v5 all-games scorecard (running); LOGO variance; adjudication gallery from union of
  our-loss windows; then plan Phase 6/7 — ball-state machine + viewport adapter + comparison video
  (needs an app render on a held-out game for T4). B (Dahua joint retrain) + C (field_outline v3)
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
- **Selector v2 trained at 8-game scale** (`kill_test_selector` (tool since removed) now takes fullgame dirs; held-out guard
  refuses Spencerport 05.31 / Irondequoit 06.15 in training pairs). First run was poisoned by TWO
  train/eval feature mismatches — stride (cont_* per-step vs per-frame) and size_ratio (train lacks
  sizes, eval has them). Both fixed (`49a4c68`, stride-invariant meters-per-frame + per-feature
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
  builder default committed to MAIN 50fed0e and deployed).
- **`selector_candidate_marathon` RUNNING** (task; waits for the PNG regen to free the decoder, then
  15 games, labeled-first order): `training/cli/dump_game_candidates.py` (d820c35) — active-play
  stride-8 candidate grid aligned 0-mod-8, resumable 1500-frame chunks →
  `G:\ballresearch\selector\fullgame\<game_id>\{meta.json, part_*.pkl}`, detector = hn2 (frozen
  champion). **ETA ~5-10 h/game ⇒ 3-6 days; ntfy every 3 games + completion.** Consumers when done:
  static-distractor objects per game (+review galleries), selection-level supervision at scale
  (selector re-open conditions, EXP-BALL-24), hard negatives for B.
- **B (Dahua joint build) queues after the marathon.**

## 2026-07-04 morning — PHASE 0 CLOSED; hn series closed; labeling UX upgraded; static mining validated

- **Phase 0c decode migration FORMALLY VALIDATED (byte-exact):** streaming `build_human_crops`
  rebuild of Fairport 05.30 == production store 137/137 crops, worst mean-abs 0.000/255
  (`G:\ballresearch\selector\check_0c.log`). All four Phase-0 gates now PASS (0a byte-exact eval,
  0b rank diagnostic, 0c crop rebuild, 0d viewport alignment both layouts).
- **Candidate overlays LIVE on all 15 priority sets** (2,114 frames, 100% injected, API-verified) —
  Mark labeling with dots; one click/frame = listwise identity supervision.
- **EXP-BALL-28:** soft in-field prior ± airborne dome = no tracker effect (statics hurt RANKING,
  not the path). Arc-fit gravity feature slotted for the aerial ball-state phase.

- **Detector: `hm_reolink_hn2` is the champion; the warm-restart fine-tune lever is CLOSED**
  (EXP-BALL-25/26/27): hn1/hn2 "mining" never ran (index-format crash — fixed, 8b948bd); their gains
  were +epochs; epochs have peaked (control degraded); TRUE mined round helped vs its control but
  8-ep and 2-ep variants both land under hn2. Mined crops (+2,391, vision-gated) stay in the store
  for the next FULL training run (Dahua joint build).
- **Labeling UX (Mark's asks):** (1) his single ball click (or not_visible) implies all other
  candidates negative — listwise; manual `D` = MOVING decoys only. (2) `inject_set_candidates`
  (1aaa63e) overlays OUR detector's top-K into set manifests' `context` (UI already renders dots;
  blue=top-5) — RUNNING over the 15 priority sets (task `selector_inject_sets`, ETA ~10:30).
  Labeling priorities for Mark: held-out Spencerport sets first (seg10/hard/seg3 + spc_hard_review +
  spc_tracker_uncertain1), then the 7 training-game `__hard` sets + heat_0527_c + heat_0615_lowconf.
- **Static-distractor mining (Mark's idea) VALIDATED** (`mine_static_distractors`, 1b18b6e; tool since removed): on OUR
  held-out Spc dump — **13 label-confirmed static distractor objects, top one in 98% of frames**
  (1,717 dets) — a large share of the rank-11+ burial, confirmed by existing clicks alone. The reference model's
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

Plan approved by Mark: **selection-level supervision** (dense selector supervision = labels from a
reference model, with human labels overriding them) + listwise learned emission + person/play-
density head + ball-state machine + uncertainty-aware viewport; success bar unchanged (SELECTED far
>0.809 / near+medium ≥0.978 on held-out Spencerport, EXP-BALL-16, then track continuity + viewport-divergence vs the app's framing). Branch
`feat/ball-selector` off `origin/feat/homegrown-ball-detector`, dedicated worktree
`../soccer-cam-ball-selector`, isolated server checkout `G:\ballresearch\selector\repo` (leave
`repo_hg` alone — other sessions may use it).

**Phase 0b DONE — RANK diagnostic + hn2 read-off (EXP-BALL-22):** the GT ball is in the candidates but
**rank 11+ of 24 ~40% of the time** (hard-mined GT); hn2 raised ceiling (Spc far 0.958) + near argmax
(0.467) and is still climbing → hn2 = new base detector, hard-neg round 3 justified; confidence-hybrid
flat at every threshold = saturated raw scores. Full numbers in EXPERIMENTS.md EXP-BALL-22.
Also fixed 3 stale unit tests on the branch (Reolink image-setting count, field_detect fake signature).

**Phase 0c decode migration COMMITTED (b509f02):** `build_heatmap_crops` + `mine_hard_negatives` (tool since removed) now
stream label windows via `iter_frames_from_segments` (non-combined bases = one synthetic segment);
`build_human_crops`/`build_far_label_queue` (tool since removed) switched dict → streaming. ruff + 1501 unit tests green.
STILL TO VERIFY server-side: rebuild one game's crops (Fairport) and compare vs the old store —
queued behind the 0a eval job (GPU/decode contention).

**Phase 0a PASS — BYTE-EXACT (2026-07-03 15:46).** Fresh `eval_detector --dump-cands` for BOTH
held-out games with `hm_reolink_human` reproduces the cached old-code dumps exactly: 1501/1501 frames
exact, 0 count mismatches, worst |dxy| 0.0000 px / |dscore| 0.00000 (`eval_validate_0a.log`,
`compare_dumps.py`). The refactored raw-segment eval is TRUSTED; also validates the segment-decode
path end-to-end on real 8K data (de-risks the 0c crop-builder refactor — its Fairport rebuild-compare
is still queued as the formal check).

**Phase 1 KILL-TEST HARNESS BUILT + CHAIN RUNNING (7f20d72; task `selector_kill_chain`, no time
limit).** New: `world_model/selector_features.py` (14 context dims, knockout families),
`models/selector_net.py` (listwise softmax over K+1, pooled none-logit, temperature-calibrated, lazy
torch), a selector-label builder (labels from a reference model, with human labels overriding them —
plumbing-verified on real Spencerport data:
12,313 → 393 supervised dump frames) and a kill-test trainer (learned-argmax + rerank-emission replay +
knockout sweep); both removed from the repository (private archive). Chain: dump Cleveland + Chili with
`hm_reolink_hn2` (~80 min each, measured) → build labels → kill test on held-out spc/iron hn2 dumps.
**Verdict in `G:\ballresearch\selector\kill_chain.log` ~19:15–19:45. GO = learned argmax ≥ +0.15 far
AND near vs 0.264/0.467 (hn2 raw argmax), both games.**

**Phase 0d viewport-loader audit — PASS on the untrimmed case (3/3):** vision-audited RNYFC
(`G:\ballresearch\selector\viewport_audit.py` → `vp_audit_rnyfc\*.jpg`): source-panorama crop at
the converted camera-framing file (x,y) vs the `-once-processed.mp4` frame at the same global index — all 3
samples pose-exact (same instant), crosshair on the framed action. So (seg,f)→global mapping +
pan-center semantics are RIGHT for main-dir processed videos. **REMAINING:** the trimmed-basis case
(Reolink games whose app render sits in the upload subdir on a start-trimmed axis, e.g. held-out
Spencerport `bu14---...-05-31-2026.mp4` + `.jsonl`, `match_info.ini start_time_offset`) — audit after
0a frees the Spencerport segments. Do NOT trust Spencerport viewport math until that passes.

**Phase 2a DONE + DEPLOYED (0f6ee33; annotation checkout 3cb50af, restarted, live-verified).**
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

**v1 integration pre-built while the chain runs (59bef3d, f953e76):** `rerank`/`track_ball` accept
per-frame `miss_costs` (the learned `-log P(none)` hookup — near-excursion fix) and kickoff identity
`anchors={frame:(x,y)}` (in-radius candidates only, miss forbidden, bidirectional propagation;
unreachable anchor = no-op). Both unit-tested.

**KILL TEST RAN — NO-GO (EXP-BALL-24).** Learned selector at 2-game supervision fails the
pre-registered gate on Spencerport (argmax near −0.17 / far +0.03); Iron improved (+0.18 both) but
n=27. Knockouts: score family carries the signal; geometry features venue-overfit at this scale
(removing them HELPS far). Depth-percentile rescoring also tested → wash-to-negative (sweep_tracker
DEPTH-CAL rows). Two chain bugs found+fixed on the way: reference/dump stride-phase mismatch (fixed) and a Windows drive-colon CLI separator.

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
the private archive. Repo-side takeaways:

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
  2026-07-02). Wired into `build_far_label_queue` (tool since removed), `build_human_crops`, `eval_detector`. STILL TODO:
  `heatmap_dataset.build_heatmap_crops` + `mine_hard_negatives` (tool since removed); validate refactored `eval_detector`
  against the old-code candidate dump; switch the two queue/crop builders from dict → streaming.

## Homegrown ball detector — first training round (2026-06-30)

**Goal (Mark):** train OUR ball *detector* (HeatmapNet, not a viewport model) so that OUR existing
tracker (`world_model.reranker.track_ball`), fed our detector's detections, follows the ball to
viewport tolerance (~10–15 m) everywhere — **matching the reference model in normal play and beating it on
far balls vs our human GT.** Pipeline at inference: `detector → existing tracker → viewport`.

**Training labels (EXP-BALL-16):** labels from a reference model, with human ball labels overriding them;
`not_visible` human frames carry no ball. Label problems (warm-up, off-field, Dahua
noise) were caught by the **crop vision-gate before any training** — always eyeball crops first. The
label-building tool was removed from the repository (private archive).

**Build.** Labels → `build_heatmap_crops` with **NVDEC hardware decode**
(`heatmap_dataset.build_heatmap_crops(hwaccel=True)`; the box is 4-core so CPU decode was the wall —
Reolink HEVC 7680×2160 decodes 102 vs 31 fps). Decode is still full-video-per-game (GOP 20–50, no cheap
seek), ~hours for many games. Reolink-primary for the first build; Dahua down-weighted later.

**Held-out eval (`cli/eval_detector.py`).** our detector over the held-out game's band (NVDEC, tiled to
fit the 1060) → `extract_peaks` → inverse-warp to source → `track_ball` → meters vs human GT (R5/10/15),
far/near by apparent size. Held-out = `heat__2026.05.31_vs_Spencerport_gold_2_away` (545 GT balls,
frames 6714–21760).

**Build DONE, training RUN on the GPU training server (2026-07-01).** Reolink build: **76,875 crops** (71,332
train / 5,543 Cleveland-val / 45,164 positive) from **15 Reolink games** (holdout Spencerport, val
Cleveland). HeatmapNet base24 40ep → `runs/hm_reolink/best.pt`, GPU-bound ~23 min/epoch. **Held-in
Cleveland val recall peaked 0.387 @ epoch 5** then flat. Orchestrated by **two scheduled tasks** (survive
a session close — a `Start-Process` launched inside a WinRM session does NOT): a build→train→eval chain
plus a watcher that early-stops training at a val-recall plateau (no new best for 6 epochs, ≥12). Logs are
**UTF-16BE** (`Get-Content -Encoding BigEndianUnicode`). Branch `feat/homegrown-ball-detector`.

**Success bar (Mark, restated 2026-07-01):** OUR `detector→tracker` must **match the reference model on
near+medium balls and beat it on far**. `eval_detector` reports, per band (ALL / NEAR+MED / FAR), our
detector→tracker hit rate and our per-frame candidate ceiling; the reference-model comparison numbers
are in EXP-BALL-16.

**RESULT (2026-07-01) — goal NOT met; clear diagnosis (EXP-BALL-16 for the table).** Held-out
Spencerport: OUR detector→tracker R15m **0.24** (median 51 m) — does NOT follow the ball. Our detector
SEES the ball (ceiling **0.95**) and our tracker works on clean candidates, but the join is **0.24** → the
gap is **SELECTION**: our top-k=24 peaks bury the ball in confident distractors and the Viterbi tracker
locks onto the wrong trajectory (NEAR 0.067 is worse than FAR 0.288).

**OVERNIGHT PDCA 2026-07-01→02 (EXP-BALL-17..20). Tooling: `cli/eval_detector --dump-cands` →
`cli/sweep_tracker` replays the tracker under many configs in SECONDS off a cached candidate dump.**

**Wins (validated on TWO held-out games, Spencerport + Irondequoit):**
1. **Teleport gate was the far bug.** The tight meters-space gate hard-excluded the true far candidate
   (meters ill-conditioned near the far touchline). Loosening it lifts **far R15m 0.288 → ~0.65**, median
   **51 → 12 m**, and the tracker finally beats score-argmax. Cross-validated (Iron far 0.455 → 0.727).
2. **Corrected an overfit:** the single-game optimum (a0.3/mj40/v20) was Spencerport-tuned; robust default
   is **a1.0/mj25/v12** (α raised because the hard-neg detector's scores are now worth trusting).
3. **Hard-neg fine-tune** cleaned candidates + lifted near *detection* (argmax 0.244 → 0.378); recall/
   ceiling held. Detector generalizes (Iron ceiling 0.91–0.94).
4. **Fixed the BAR:** a viewport/camera-centre stream is camera *framing* (~53 m from ball), NOT
   detection, so it is not a ball bar. Bar = far **0.809** / near+medium **0.978** (0.845 overall); our ceiling (0.933/1.0)
   exceeds it, so the goal is achievable via selection/score.

**Scorecard vs goal** (far>0.809, near+medium≥0.978): FAR **~0.55–0.73** cross-validated (was 0.288 — big,
tractable, candidate-quality-limited). NEAR **~0.19–0.31** (was 0.067) — the OPEN problem.

**Near is DETECTOR-quality-limited (diagnosed, EXP-BALL-19/20):** the ball is in candidates 94–99%
(ceiling), but the detector scores a distractor above the near ball ~60% of the time (argmax near only
0.38 Spc / 0.06 Iron), and the confidence-hybrid can't rescue it (raw sigmoid is saturated ~1.0). The two
tracker levers are exhausted (teleport fixed, cross-validated). **So the remaining gap on BOTH far and
near is DETECTOR candidate quality, not the tracker.**

**Validated architecture / next levers:** (a) **detector** — near-focused training (size-adaptive heatmap
targets so big near balls score high; near-distractor hard-negs) and the **high-value labels Mark
offered** (far balls, distractor-disambiguation, new venues — never normal play); (b) **selector** — a
mode-aware / per-frame-competitive path for the near far↔near excursions the single global-smooth Viterbi
can't follow. Second hard-neg round (hn2) ran overnight. Detector artifact now = `runs/hm_reolink_hn/best.pt`.

## Game-phase detection — untrimmed-KO opt-in localize + PRODUCTION-SAFE (2026-06-30, latest)

Committed on `feat/phase-detection-game-start`: `3638bab` (detector) + `6888858` (S1 guard docs);
NOT pushed. See EXPERIMENTS.md **EXP-PHASE-14** for the full write-up.

**Trimmed reolink 54/63 (86%) — up from 53/63 (EXP-PHASE-15, 2026-07-01):** halftime anchor is now
Mark's "whistle just before the field-empty; else the decline onset", with **central** dip selection
(a first-half stoppage can be the longest empty) and KO **decoupled** from the output HT (`ht_ko`).
HT 14→15/18 (W.Seneca +163→−2s), KO 13/15 unchanged, 2H 14/18, END 12/12; fixtures byte-identical.
Default `PHASE_HT_MODE=dipfirst` (revert with `=committed`). The opt-in-localize structure stands:
`fuse_phases(..., localize=False)` default (trimmed CLI + fixtures never localize); `detect_phases`
passes `localize=True`.

**Combined-video (untrimmed = production regime) KO: 9/14 within-10s** (b74f0a0 was 8/13). Fix =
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
(`game_start_method = phase_detection`, commit `55bf501`): Reolink-first, Dahua→NTFY fallback, `ko_trustworthy`
gate, 60s trim backup. Accepted the 64% display accuracy + human-verify (safety bar met; the gap is display-quality,
caught by the S3 verify loop, not trim-safety). Verification: 131 tests green. Post-trim display continues to use phases regardless.

## Game-phase detection — kickoff signature + GT review (2026-06-30, earlier)

Interactive GT review (Mark verifying each off-boundary on YouTube) + two detector passes.

**GT corrections found + written to game.json (source=human):** 06.06 Fairport KO was invalid
(mapped before video start) → start-truncated; 06.10 HT 42:23→**44:25** (the 42:23 was the ref's
attention-whistle; the detector's 44:23 was right); West Seneca END → end-truncated. Truncation now
has explicit `truncated_start`/`truncated_end` booleans (see DECISIONS 2026-06-30); `trunc_flag.py`
is in the repo; phase_eval scores truncated games **per-boundary** (valid boundaries still count).

**Detector — signature-driven kickoff (commits 40e7720, c6c378a):** KO/2H now = a CENTER static-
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
it finishes its current correct-geometry run; the new store takes its output afterwards.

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
- **Steps 3–5 (viewport/detections/track converters) — DONE + validated (2026-06-27).** Research-only converters
  (not in this repository) wrote per-game sidecars + `README.measurements.md` provenance next to each video on F:: the
  converted camera-framing file `{seg,f,x,y}` (a research conversion of the app's camera center; not the app-native
  `<video>.mp4.jsonl` `{t,xy}` the phase detector reads), a reference-detection sidecar, and `ball_track.jsonl`
  `{seg,f,x,y}` (gamedata `track.jsonl` was already this shape).
  **Coverage: viewport 55, detections 28 (completed games), ball_track 27; READMEs 69.** Validated on `flash__2024.05.01_vs_RNYFC_away`: viewport 125,127 rows =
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
  - Thin viewports — `heat__2024.05.31_vs_Fairport_home` (82) + `flash__2025.06.14_vs_Vestal_home` (841): the app's
    `-once-processed.mp4.jsonl` camera-framing sidecars were **truncated** (only 82/841 per-frame lines). Conversion is
    faithful; the viewport needs the app's processing **re-run** on these games. Detections are unaffected.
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
  `https://<annotation-server>/static/field_review/index.html` (staged into the running annotation server's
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
  **`https://<annotation-server>/static/field-edit.html`** (`/api/fieldv2/*`). Deployed additively into the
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
  **`https://<annotation-server>/static/phase-edit.html`**; lists 103 (27 manifest-verified, 6 pw seeds, rest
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
3. **converted camera-framing file** (research conversion, not the app-native `.mp4.jsonl`) — convert the 61 app viewport (camera-framing) dumps → next to video `{seg,f,v}`.
4. **the reference-detection sidecar** — next to video, for completed games.
5. **`ball_track.jsonl`** — migrate gamedata `track.jsonl` → next to video.
6. **Repoint `gamedata.py` (`gd`)** to read the per-game video dir; update `F:\DATA_INVENTORY.md`. Stop writing measurements
   to manifest.db (legacy DBs droppable AFTER the full audit verifies extraction).
7. **FULL METADATA AUDIT (Mark-requested):** iterate ALL ~103 games, assert each has a complete sidecar set —
   `game.json` (polygon + game_state + offset table + corrupt[]) and every available stream (reference det/viewport,
   ball_labels, ball_track) — emit a per-game completeness report (what's present / missing / rescued-from-where).
   Only after this passes are the manifest.db files safe to retire.

Primitives (locked): point `[x,y]` · detection `[x,y,conf]` · viewport `[cx,cy,w,h]` · polygon `[[x,y]]`. Tooling
developed in-repo (generic data plumbing — `training/data_prep/`), synced to the box via git branch to run on F:/D:.

## OVERNIGHT AUTONOMOUS RUN (2026-06-26) — summary

- **EXP-BALL-15:** an aspect-distorting resize that squishes Dahua frames vertically puts ~16% of confident
  top-1 detections on a different object (the isotropic-everywhere rule for this repository's preprocessing
  is in DECISIONS 2026-06-26).
- **recall_train finished — EXP-BALL-14:** far-band loss weighting is NEGATIVE. Abandon loss-weighting; the
  lever is venue DIVERSITY.
- **Viewport index** (the app's camera framing) built for 61 registry games.
- **Corrupt-segment scan:** results taken under heavy decode load were unreliable; 06.08 remains the only
  CONFIRMED-corrupt game. Re-run the scan on an idle box before trusting it.
- **N=16 curve rerun** stays queued (reuse `crops_game` + 06.08 decode-skip; low value — flat curve).

The detailed run log moved to the private archive.

## Active focus: targeted far-RECALL training experiment (EXP-BALL-13); data-scaling curve halted at 4 rows

Branch: `feat/homegrown-ball-detector`. All curve runtime lives in **server scratch
`<research-dir>\`** (per CLAUDE.md: no one-off scripts in the OSS repo); only generic data-prep code is
repo-resident. The v4-heatmap focus below is still the architecture — the data-scaling curve is its
data-scaling study.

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
- **The "5× worse than the app's framing" headline was measured on far-third-only GT.** The gap holds on clean human
  GT (`spc_normal1`: our tracker 0.153 vs app viewport 0.748, EXP-BALL-09) but that sample covers only far-third play. Re-scoring
  with the circular 0.958 app-viewport baseline removed (EXP-BALL-08): honest baseline = **0.748** app viewport (not 0.958).
  The reference model's raw detector's per-band selection success on 06.15 climbs **0.27 far → 0.57 mid → 0.71
  near** (EXP-BALL-10); our detector's mid/near selection there was not measured. The measured gap is the **far third**.
- **Far is NOT a tracker problem.** Our shipped meters-Viterbi/Kalman `track_ball` adds nothing on far
  (0.153→0.153) and the tracker *hurts* — its Viterbi stage's 6 m/frame teleport gate hard-forbids the correct far candidate as an
  "impossible jump" (82.5% of recoverable misses; median forbidden displacement 67 m, because far m/px is
  0.09–0.19) (EXP-BALL-11).
- **Decisive test (EXP-BALL-12):** a simple smoothing baseline **more than doubles** our shipped tracker on far
  (0.153 → 0.342) and beats both Viterbi variants (an optional variant reached 0.369 on our detector's output). Oracle decomp: a *perfect* per-frame
  selector = **0.811** with no smoothing, collapses to **0.369** through the same baseline (the baseline is
  a ~16–19 m floor); our detector through it (0.342) already sits on it. Our detector's far argmax is only
  **13.5 % ball-centered** (median 25.6 m off).
- **Verdict / where work goes now:** (1) **Detector far-RECALL is the dominant remaining wall** — the venue-
  diversity curve + new far-label sets are the *only* path to reference-class far; **no more selection
  engineering is warranted.** (2) **Banked, not yet shipped:** simplify the far-band selector to the simple
  smoothing baseline (or at minimum drop the teleport gate behind a far-band flag) for a cheap ~2.2× far win —
  **gated on a near/mid no-regression check** that needs a continuous near/mid candidate stream (GPU/decode →
  post-curve). (3) **Flagged for a post-curve detector experiment:** does a different operating input
  resolution for our detector raise far argmax?
- All five experiments CPU-only; the data-scaling **curve (N=8) was confirmed byte-undisturbed** throughout.
  Committed EXP-BALL-08..12 to EXPERIMENTS.md (`7660f9b`→`933099e`), branch not pushed.

### 2026-06-24 — Rebuilt 6/15 FAR set `heat_0615_gaps1` GAME-WIDE from complete dets — Mark's 51 labels preserved
- **`heat_0615_gaps1` was only the early game** (53 frames, built while the 6/15 reference-model detection
  pass was still partial, ~frames 0–15980). Now that the pass is **DONE (5408/5408)**, rebuilt it GAME-WIDE:
  far-field frames across the WHOLE active-play game.
- **191 frames total** (was 53): **142 newly-added** game-wide frames + **49 force-included** Mark-labeled
  frames not already selected (2 of his 51 were already selected). **108 frames are pre-seeded with a hint
  from a reference model** (Mark accepts or corrects it); the rest carry no reference hint and Mark sets the
  position. The manifest spans
  frames 320–98440 (including Mark's earlier labelled frames).
- **MARK'S 51 LABELS PRESERVED (the critical constraint).** `labels.json` is owned by the SERVER (keyed by
  `frame_idx`, written only by the `/result` POST), NOT the builder — the builder clears ONLY `strips/` and
  rewrites `manifest.json`, never `labels.json`. **All 51 of Mark's labeled `frame_idx` are force-included in
  the new manifest** (read from `labels.json` at build time and forced into the selection so each labeled
  frame's strip is re-decoded and shows as done, not orphaned). New builder
  `<research-dir>\build_0615_set_gamewide.py` (copy; **seek-based PyAV decode** ~3 min vs ~15 min
  sequential; existing `build_0615_set*.py` + `heat_0615_normlowconf1` untouched). Defensive `labels.json` backup kept at
  `det0615\heat_0615_gaps1_labels.bak_*.json`.
- **Verified live (no restart):** `labels.json` byte-identical (51 labels, 9851 B, LastWrite unchanged).
  `GET /api/far-label/heat_0615_gaps1` → 200, **n_frames=191, labeled=51, n_mark_labeled=51**; list shows
  191/51 (and `heat_0615_normlowconf1` still 116/4, untouched). **All 51 Mark `frame_idx` present in the new
  manifest, 0 orphaned labels.** `/strip/{i}` → 200 ~5.5 MB for new far frames (16300, 18680, 98440) + Mark
  frames (320, 10000). **Vision-checked NEW far frame 18680** (far, pre-seeded hint): small far ball
  high on the field near the far touchline, the reference-model hint crosshair on it, inside the green polygon — exactly
  the reference-weak far case the set targets.
- **Ready-to-click URL:** `https://<annotation-server>/static/far-label.html?set=heat_0615_gaps1`
  (140 frames still unlabeled; F far-sweep / click ball / N not-visible / O out-of-play).
- **All protected jobs alive + undisturbed afterward** (CPU-only build): orchestrator (3620, running N=4),
  iter_run (280, N=4 worker), `detect_0610.py` (6900, advancing 300/5736), annotation 8642 (9688) — no
  restart; `curve.jsonl` unchanged (2 rows N=1,N=2). See EXP-BALL-05.

### 2026-06-24 — Built 6/15 hard-NORMAL active-learning set `heat_0615_normlowconf1` (EXP-BALL-05)
- **Read at the time: the detector's bottleneck is NORMAL play, not far balls** (the NORMAL split later turned out to be far-third only, EXP-BALL-08) — the corrected curve's rows:
  NORMAL R15 = 0.155 (N=1) / 0.081 (N=2) on the pre-label proxy set, where the app viewport's 0.958 is circular (EXP-BALL-08); on the later human-labelled `spc_normal1` set, our N=4 detector scores 0.153 vs the app viewport's 0.748; HARD R15 = 0.386/0.22 vs the app viewport 0.11. So
  the highest-value human GT now is **hard-NORMAL** frames: ball in the mid/near field — the normal-field discrimination cases (true ball vs players/shadows/
  corner flags/goalmouth clusters) the model keeps failing.
- **Built `heat_0615_normlowconf1` (116 frames)**: mid/near-field (NORMAL band) frames from 6/15's active
  play, **excluding the 53 `heat_0615_gaps1` frames** (span 1980-102120). Every frame is **pre-seeded with a hint from a
  reference model**, which Mark accepts or corrects. New builder `<research-dir>\build_0615_normlowconf.py`
  (copy; existing builders + `heat_0615_gaps1` untouched).
- **Manifest `band:"normal"`, `far_cut:0`** so the labeler classifies NO frame as "far" — these are reached
  via the **Next-unlabeled (U)** sweep / the pending auto-advance fix, NOT the far (F) sweep (every frame is
  reachable today via `gotoUnlabeled`, which has no far/seeded gate; the pre-seeded hint still renders).
- **Ready-to-click URL:** `https://<annotation-server>/static/far-label.html?set=heat_0615_normlowconf1`
  (use **U / "Next unlabeled"**; C accept the pre-seeded hint, click to correct, N not-visible, O out-of-play).
- **Verified live (no restart):** `GET /api/far-label/heat_0615_normlowconf1` → 200, 116 frames, band=normal;
  listed in `/api/far-label`; `/strip/{i}` → 200 ~5.4 MB. **Vision-checked 4 strips** (hint+polygon overlay):
  all NORMAL mid/near band, on-field, hard cases (FP-on-player / at-feet / goalmouth
  — exactly the discrimination bottleneck). **All protected jobs stayed alive** (orchestrator 3620, iter_run
  280); `detect_0615.py` finished cleanly on its own (DONE, 5408/5408); curve.jsonl unchanged. See EXP-BALL-05.

### 2026-06-24 — 6/15 Irondequoit field polygon wired into the v4 field editor for human tightening
- **Goal:** let Mark drag-tighten the auto-detected 6/15 field polygon instead of redrawing it.
- **Created v4-field-store entry** `D:\training_data\v4_fields\heat__2026.06.15_vs_Irondequoit_away\`
  (3 files, matching the existing siblings' schema exactly):
  - `frame.jpg` — full-res 7680x2160 active-play frame (frame ~50000, t=2523.4s, mid first-half),
    extracted CPU-only via **PyAV** (no GPU; curve untouched).
  - `polygon.json` — the auto polygon pre-loaded as the draggable starting shape (10 pts), copied from
    scratch `<research-dir>\det0615\field_polygon_0615.json`, **source kept
    `auto_field_detection_unverified`** so Mark's first Save flips it to `human_field_edit`.
  - `meta.json` — `{game_id, src_w:7680, src_h:2160, canonical_paths:[the scratch polygon JSON]}`.
- **Editor (the SAME annotate.html field editor, v4 branch on port 8650, served live by uvicorn from
  `G:\v4bench\wt`):** the server's `_v4_store_by_game()` resolves a game by `meta.json["game_id"]`
  (NOT dir name) and the GET/POST `/api/field-boundary/{game}` endpoints branch to this store when the id
  matches. **No restart needed** — the resolver re-scans the dir on every request; verified the new game
  appears live.
- **Ready-to-click URL:**
  `http://<annotation-server>:8650/static/annotate.html#field/heat__2026.06.15_vs_Irondequoit_away`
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
  rebuild picks it up with no extra sync. **Still manual:** if 6/15 has already been archived to
  `<archive-dir>\guzzetta__2026.06.15_vs_Irondequoit\` with a baked-in field polygon, re-copy the
  tightened polygon there too (the curve's crop builder reads the archived copy). Until then, nothing else
  to sync — the v4_fields store is itself on the resolver path.

### 2026-06-24 — 6/15 Irondequoit active-play windows persisted + wired into the active-play filter (EXP-BALL-04)
- **Persisted Mark's exact active-play windows** for `heat__2026.06.15_vs_Irondequoit_away` in the EXISTING
  canonical store **`G:\ballresearch\play_windows.json`** (the 2026 active-play store consumed by
  `gamedata_sources.play_windows()` / `iter_run.py` / `orchestrator.py`; 2024-25 games use `manifest.db`
  `game_phases`). Keyed **`guzzetta__2026.06.15_vs_Irondequoit`** (the private archive's directory convention
  every existing entry uses; Heat archives carry the legacy `guzzetta__` prefix). Frames computed at the
  raw video's **true 19.815 fps** (verified `average_rate=19.8149`, 108160 frames) — NOT the `FPS=20` proxy
  the other 2026 entries use: kickoff f1902, halftime [49459,58117), game-end f105714 → ACTIVE PLAY
  `[1902,49459) ∪ [58117,105714)` (88% kept). Backup `play_windows.json.bak_0615_*`.
- **Wired into the far-label builders** `build_0615_set.py` (full) + `build_0615_set_partial.py`: added an
  AUTHORITATIVE window gate (`active &= {f: inplay(f)}`, reading the canonical windows), so warmup/
  halftime/post-game outside Mark's windows is hard-excluded. **NOT re-run** — the full rebuild waits for `detect_0615.py`; the
  partial set Mark is labeling is untouched. Backups `build_0615_set*.py.bak_winsgate_*`.
- **Verified (read-only):** dry-run mask f1000✗ f5000✓ f52000✗ f70000✓ f106000✗ all PASS (half-open
  boundaries). **All three protected jobs still alive** afterward (orchestrator 3620, iter_run
  15576, detect_0615 3628; detect advanced 25980→27980; `curve_gpu.flag=2` unchanged).

### 2026-06-24 — Added 6/15 Irondequoit game to the archive (pending detections; additive, curve untouched)
- **New game archived + registered: `heat__2026.06.15_vs_Irondequoit_away`** (Reolink, 19 segments).
  Raw full-field + segments + combined copied to `F:\Heat_2012s\2026.06.15 - vs Irondequoit (away)\`
  (size-verified: raw 14,225,519,643 B, combined 14,380,725,627 B, 19 segs 14,389,654,529 B — all match
  source `D:\soccer-cam-storage\2026.06.15-18.27.13\`). Added to `F:\training_data\game_registry.json`
  (now 103 games; backups `game_registry.json.bak_*` kept) with `trainable=false`, `has_labels=false`,
  and a new `detections_status` note = **pending**.
- **NOT yet trainable — no detections.** The app's processing run **crashed on 6/15**;
  its `.mp4.jsonl` camera-framing sidecar covers only the first 54.5 s (f1–1078), and no separate detection run existed yet. So there is **no reference-label archive entry** and **no `F:\gamedata`
  labels** for this game — it is invisible to the running curve. **Verified the orchestrator + iter_run
  were still running and curve.jsonl unchanged after this work** — purely additive.
- **Why it matters (see GAMES.md):** 6/15 is the **FIRST game shot after the 2026-06-15 Reolink contrast
  calibration** (DECISIONS 2026-06-15) — high-value for far-ball detection IF the calibration helped.
  Prioritise it for detections + a pre/post-calibration far-ball-contrast comparison once labeled.
- **Status:** not trainable until it has labels; the human label sets in the entries above followed.

### 2026-06-24 — Built 6/15 far-label CONFIRM set `heat_0615_gaps1` from PARTIAL CPU detections (curve untouched)
- **Built a 53-frame high-value far-label set from the in-progress CPU reference-model detection job**
  (`detect_0615.py`, still running — covered ~frames 0–15980 at build time).
  Set: `D:\training_data\far_label\heat_0615_gaps1\` (53 strips + `manifest.json`), served at
  `https://<annotation-server>/static/far-label.html?set=heat_0615_gaps1`
  (`GET /api/far-label/heat_0615_gaps1` → 200, 53 frames; `/strip/{i}` ~5.6 MB full-frame JPEGs).
  **43 frames pre-seeded with a hint from a reference model (Mark accepts or corrects it), 10 with no hint
  (Mark sets the position)**.
  Confirmations persist by `frame_idx` in the server's `labels`, so the later game-wide rebuild loses nothing.
- **Field polygon was NOT empty** — `det0615\field_polygon_0615.json` already held a valid 10-pt human
  field edit (`source: human_field_edit`); vision-checked against a 6/15 frame, traces the field tightly.
  No ONNX/approx polygon needed.
- **Builder:** `build_0615_set_partial.py` (copy of `build_0615_set.py`, **seek-based decode** instead of
  sequential — 56 s vs ~15 min for the full clip). All CPU (`G:\v4bench\wt\.venv`); **GPU curve never touched.**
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
  (`<research-dir>\orchestrator.py`, console log `orchestrator.console.log`) advancing N=1,2,4,
  8,16. N=1 verified: GPU 27–72% util, 1.7 GB VRAM, loss 0.012 @ step 2k. It reuses 4 cached crop dirs
  and decodes the other 12 games (~35 min/game) → a multi-hour autonomous job. **GPU was idle (4%) and
  the reference model was NOT running** when launched — no contention; 10 GB/16 GB RAM free.
- **Trustworthy result so far (HARD/far split, human GT):** detector R15 ≈ **0.39 vs the app viewport 0.11** (reference raw detections 0.411, EXP-BALL-08) —
  the detector **beats the app's framing on hard/far balls** (the reference model's raw detections, 0.411, remain slightly ahead; this held across the buggy curve too; HARD GT is clean,
  92% in eval mask). The NORMAL collapse number from the old curve is **not interpretable** (4-game train
  + confounded GT).
- **NORMAL eval is confounded (must fix before believing any normal number):** the curve's NORMAL GT =
  confident reference-model detections near the app viewport, with **no on-field test** → **45% (128/283)
  off-field or outside the eroded eval band-mask**, capping the ceiling ~0.55 regardless of the model.
  A CPU-only `reeval_clean.py` (server scratch) re-scores with an on-field + in-band NORMAL GT
  to separate artifact from real weakness.
- **NORMAL-eval honesty FIX (2026-06-24, EXP-BALL-03):** confirmed the existing Spencerport human labels
  (`spc_clip1..5`, dense + continuous) are **FAR-ball GT**, not normal-play GT — vision-verified (every
  sampled label is a small far ball near the far touchline; y 104–604 of 2160). They already (correctly)
  feed the HARD split; there was NO human normal-play GT, so the NORMAL split had to fall back to the
  confounded reference-derived proxy. Fix = **one new human pass**: built far-label set **`spc_normal1`
  (141 frames, Spencerport 9460–10020 — an active-play stretch in the eval window, expected to be near/mid-field (EXP-BALL-08: its labels are
  far-third only), in the
  clean gap between spc_clip3 and spc_clip4)** with the canonical `farlabel_clip.py`; served live at
  `https://<annotation-server>/static/far-label.html?set=spc_normal1` (GET /api/far-label/
  spc_normal1 → 200, 141 frames). Wired `iter_run.py` + `reeval_clean.py` so the NORMAL split prefers
  human `spc_normal*` labels (HARD excludes `spc_normal*`), falling back to the reference model proxy only until
  labeled — so the running curve is NOT broken, and the moment Mark labels `spc_normal1` the next N (and
  any `reeval_clean.py` re-run) reports an honest NORMAL R15 with zero further code changes.
  **ACTION FOR MARK: label the 141 frames at the URL above** (click the ball / `N` not-visible / `O`
  out-of-play; ~141 clicks) to make the venue-diversity NORMAL number interpretable for the first time.

### What to check next (for the next session / Mark)
1. **Curve progress:** `Get-Content <research-dir>\curve.jsonl` (rows append as each N finishes;
   N=2/4/8/16 build crops first so they take longer). Confirm each `iter_N{N}.log` shows
   `train roots (N games)` = the full count (NOT 4) — that's the bug's signature.
2. **Orchestrator alive:** `Get-CimInstance Win32_Process -Filter "Name='python.exe'"` | grep
   `orchestrator.py`. If dead, relaunch detached (see orchestrator.py header).
3. **Then answer the venue-diversity question honestly** (does NORMAL R15 rise with N on the *corrected*
   curve?) using `clean_eval.py`'s clean_normal split, and update EXP-BALL-02.
4. **GPU coordination:** the box is shared with the reference model (DirectML/iGPU) + the pipeline. Curve uses CUDA;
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
The bbox/YOLO approach FAILED the first honest eval — **12% far-recall vs the reference model's 74%**
(center-distance vs Mark's human ground truth): a 3-8px ball is at/below the detector stride and
IoU-mAP is meaningless. **v4 is now a ball-center HEATMAP + multi-frame detector** (see DECISIONS
2026-06-15; external survey + the bbox & pretrained-zero-shot baselines archived on
`F:\archive\v4_detector\`). Runtime + training pipeline =
**dewarp (native-res field-band crop) → polygon-mask (human-verified polygon, far margin) →
3 consecutive grayscale frames → compact U-Net → center heatmap → peak.**
- Built + **smoke-verified end-to-end**: `training/models/heatmap_net.py`,
  `training/data_prep/heatmap_dataset.py`, `training/train_v4_heatmap.py`, `tests/test_heatmap.py`.
  Eval = center-distance far-recall vs the reference model 74% (Irondequoit held out).
- **Blocked on human far-ball labels.** Far-label tool (annotation server `:8650`, Tailscale
  the annotation server) was rebuilt **gap-centric** ("ball went far and got lost"
  frames): sets `heat_0527_segA/b/c/d` (~362 gap frames)
  await labels; `irondequoit` (162) = eval GT. Tool: shows each set's pre-seeded reference-model hints (manifests are built outside the server), `F` jumps gap-to-gap, arrow
  marker, full-height strips.
- Field polygons human-edited via the unified, **resolution-aware** `annotate.html` field editor
  (`/api/field-boundary` now serves the 7680×2160 v4 clips from `D:/training_data/v4_fields`).
- Edge budget: 90 min @ 20 fps in <24 h = 1.25 fps; the heatmap net runs far faster on CPU
  (ONNX/CoreML/TFLite). Optimize for accuracy, not speed.
### OVERNIGHT 2026-06-16 — trained + evaluated; full record in `V4_HEATMAP_EXPERIMENTS.md`
Mark reviewed far balls on `heat_0527_segA` (62) + `_d` (8) in a tool pre-seeded with reference-model hints
(the record does not distinguish accepted hints from corrected or newly placed positions) and rejected 34
reference-model FPs. Ran the heatmap
training/eval program on the 1060 (venv `G:\pipeline_work\fk\.venv`, `torch\lib` on PATH). Key outcomes:
- **Root-cause bug fixed (committed):** the field band was cropped at the ground far line with no upward
  margin → ~33% of very-far GT balls were cropped out (uncountable). Fixed: band built from the
  far-margin-expanded polygon (`heatmap_dataset.py`, default `far_margin=400`). Honest denominators now
  match the reference model (all=162, veryfar=131).
- **Crop-eval (localization given a window): champion J (base24, aug2=blur+illum, wd5e-4) veryfar 0.78,
  recovers 25/39 (64%) of the balls, at all distances, that the reference model missed** (crop-localization task; the reference model's 0.74 is a full-frame score, so not a like-for-like comparison). Big levers: band fix,
  human labels, photometric+blur augmentation.
- **⚠ Full-frame SEARCH eval (the real task, = how the reference model's 0.74 is measured): J only 0.29 veryfar,
  false-fires on 76% of frames. We do NOT yet beat the reference model on the real task.** The crop-eval overstated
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
  crushes far balls to too few pixels — sweep {3264,5120,7680}, pick the lowest that beats
  the reference model on far balls; match train+infer resolution.
- **Benchmark sources confirmed** on F: — Reolink `heat__2026.05.27_vs_Chili_Vortex_away` (20 segs)
  + Dahua `flash__2024.05.01_vs_RNYFC_away`. Registry: **23 trainable Reolink games, all
  `labels=False`** (the labeling gate), + 42 dahua_segments + 8 dav_only.
- **Hardware plan**: diagnose bottlenecks/timing on the server GTX 1060, then fan training-config
  experiments across all 3 GPUs (server + jared-laptop RTX 4070 + FORTNITE-OP RTX 3060 Ti) via the
  pull-based work queue. Remote workers see only D: via SMB → serve shards from D:, stage to local SSD.
- **Next:** run the gate on the server, report GPU util.

### Done (field-outline filter — the prerequisite for v3)
The in-house **field_outline v2** keypoint model (ResNet18, 10 kpts, resolution-agnostic,
trained on labels from a reference model; its weights are not openly released — the published asset below is encrypted; v3 replaces it) is trained, validated, exported, published,
and registered:
- Trained on the full reference-labelled corpus: **53 games (dahua 1092 + reolink 592 + other 41
  frames), 1725 trainable frames**, orientation read from the game registry (not detected).
  Test split 17.1px / 0.814 IoU; Reolink ≈ Dahua → no dilution from joint training.
- Exported + parity-checked vs reference (`training/cli/export_field_outline.py --check`).
- Published as a FREE TTT model: GitHub release `field-outline-v2.0.0` on
  `mblakley/soccer-cam`, encrypted asset `field_outline-2.0.0.enc`
  (sha256 `058b287a8cf1786e87d7a3be3902ff0981f67049909ebf786f1d1d7fb10b167f`).
- Registered in TTT as seed data (`core.model_versions`, channel=stable, tier=free,
  master_key_id=mk_2026_06), applied to TTT's preview Supabase.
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
   a. Baseline labels for each Reolink game = labels from a reference model, produced
      outside the repository.
   b. A person labels far balls in a web helper that shows **warped** frames (far balls are
      bigger + uniform there). On 05-27 the far-ball footage to label came to ≈ 17.7 min/game.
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

The GPU training server (GTX 1060 6GB; CUDA visible from WinRM). Footage + CUDA are
local there — run training there, not on this dev box. Credentials for the server's training account are kept outside the repo.
T:\ = the training server's video share (test folder). Bash tool strips Windows backslashes — use `/c/...`.

### Processes (server + remote workers)

| Process | Machine | Port | What it does |
|---------|---------|------|-------------|
| PipelineAPI | Server | 8643 | FastAPI, sole SQLite accessor for registry + work queue |
| PipelineOrchestrator | Server | — | Populates work queues via API every 60s |
| PipelineWorker | Server | — | Pulls stage/tile/QA/review tasks |
| AnnotationServer | Server | 8642 | Human review UI (on the private tailnet) |
| PipelineWorker | jared-laptop | — | Tile/label/train (RTX 4070, CUDA) |
| PipelineWorker | FORTNITE-OP | — | Label/tile (RTX 3060 Ti), yields for games |

**Restart server services:** `powershell -ExecutionPolicy Bypass -File training\pipeline\install_service.ps1`
**Deploy remote worker:** `powershell -ExecutionPolicy Bypass -File training\worker\deploy_worker.ps1 -Machine laptop|fortnite`

## Storage architecture

```
F: (USB, 15TB)   — PERMANENT archive. Original videos (F:\Heat_2012s, F:\Flash_2013s),
                   pack files (F:/training_data/tile_packs/{game_id}/*.pack). Server only.
D: (HDD, ~1.8TB) — SERVING (SMB-shared on the LAN). manifest.db per game,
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
