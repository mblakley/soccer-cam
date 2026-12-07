# Import footage from a folder: roadmap

**Status: deferred, not scheduled yet (decided 2026-12-06).** No design yet; this records the need and what already exists.

## The need

Mark, 2026-12-06: "We definitely need to be able to import footage from a folder." A user without a
live camera connection, or with an SD-card dump or phone videos, points the app at a folder and the
footage goes through the same steps as a camera download: grouping, combine, trim, the processing
pipeline, upload and reporting. Decided the same day: deferred, not scheduled yet.

## What exists today (origin/main 893d25a0)

- **No import source.** No local, folder, offline or manual camera type; only `dahua` and `reolink`
  register as cameras (`cameras/dahua.py:1176`, `cameras/reolink.py:1640`). `integrations/recordings/`
  is a reporting sink, not a footage source.
- **How footage enters now.** `CameraPoller` lists the camera's files with their start and end times
  (from the camera's search results, not filenames), groups them into a
  `storage/<YYYY.MM.DD-HH.MM.SS>/` folder (`task_processors/camera_poller.py:60-122`), records each as a
  `RecordingFile` in `state.json`, and queues the download. `DirectoryState` only loads folders named
  in that format (`models/directory_state.py:180-188`).
- **The rest already runs without a camera.** `StateAuditor` queues the combine for any group whose
  files are all downloaded and that has no `combined.mp4` (`task_processors/state_auditor.py:273-280`),
  then drives trim and upload from the group status. Combine accepts any `.dav`/`.mp4` name
  (`task_processors/tasks/video/combine_task.py:64-93`) and writes the timeline sidecar from each file's start time.
- **Game details.** `match_info.ini` comes from the schedule sources, phone questions or phase-based
  start detection; a game can also be picked on the dashboard (`/recordings/{name}/game`).
- **Reporting needs a camera identity.** The recording sink skips files whose camera has no registered
  id (`integrations/recordings/sources/ttt.py:233-245`).
- **UI building blocks.** The setup wizard already has a server-side folder browser
  (`web/setup/router.py:1323`); the tray opens the dashboard.
- **Tests.** Helpers that build a group folder by hand: `tests/integration/test_full_pipeline_e2e.py:143`
  and `tests/test_pipeline_discovery_processor.py:30`.

## Questions for the design

1. Where segment times come from for files without a camera listing: container creation time, file
   modified time, a camera filename pattern, or a start time the user enters.
2. Copy or move the files into the group folder.
3. Which camera identity an import reports under.
4. Imported files must be written as already downloaded, or the auditor hands them to a real
   camera's download step (`state_auditor.py:256-270`).
5. What to do when an import overlaps an existing group's times (today it would merge).
6. Whether the import page asks for the game details up front.
7. Dedupe and re-import: there are no content hashes today, only state and the timeline sidecar.
