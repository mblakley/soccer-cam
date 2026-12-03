# Phase SC-4 — Highlight Compilation & Delivery

**Status**: DONE — shipped on `main` (see the 2026-07-03 reconciliation in [ROADMAP.md](ROADMAP.md)). The checklist below was never ticked and is kept as the original plan.
**Depends on**: SC-3 (clip generation pipeline must be working)
**Goal**: Extend the clip pipeline to compile per-player highlight reels from
individual clips, upload them to Supabase Storage and YouTube, and send NTFY
push notifications.

---

## Approach

When a user requests a highlight reel (via the mobile app), the team-tech-tools
API creates a `highlight_reels` row with status="pending". Soccer-cam's
ClipDiscoveryProcessor (from SC-3) is extended to also check for pending
highlight reels via the API, and queues a HighlightCompilationTask when all
clips for the reel are ready.

### Compilation flow

```
ClipDiscoveryProcessor (extended from SC-3)
  └─> Calls API: get pending highlight_reels
  └─> Calls API: get clips linked to each reel
  └─> Verifies all clips have status="ready"
  └─> Queues HighlightCompilationTask
      │
ClipProcessor (reuses SC-3's queue)
  └─> Downloads clips from Supabase Storage (or uses local copies)
  └─> Creates FFmpeg concat file list (chronological order)
  └─> combine_videos() → highlight_reel.mp4
  └─> Upload to Supabase Storage
  └─> Upload to YouTube (direct, reusing existing YouTubeUploader)
  └─> Calls API: update highlight_reels (status: "ready", storage_url)
  └─> Send NTFY notification
```

### YouTube upload

Highlight reels are uploaded directly from soccer-cam to YouTube, following
the same pattern as the existing `UploadProcessor` / `YouTubeUploader`. This
keeps the upload flow consistent — soccer-cam already handles YouTube OAuth
tokens, playlist management, and retry logic.

### NTFY notification

Reuse the existing `NtfyAPI.send_notification()` to push a notification when
a highlight reel is ready. Simple fire-and-forget — no interactive response
needed.

---

## Key Files

### New

```
video_grouper/
  task_processors/
    tasks/clips/
      highlight_compilation_task.py   # BaseTask — concatenate clips into reel
```

### Modified

```
video_grouper/
  task_processors/
    clip_discovery_processor.py       # Add pending highlight_reels discovery
    clip_processor.py                 # Add HighlightCompilationTask handling
    register_tasks.py                 # Register HighlightCompilationTask
  services/
    moment_api_client.py              # Already has highlight methods from SC-1
```

### Existing (reused)

```
video_grouper/
  utils/ffmpeg_utils.py               # combine_videos() for concat
  utils/youtube_upload.py             # YouTubeUploader for direct YouTube upload
  api_integrations/ntfy.py            # NtfyAPI.send_notification()
  task_processors/upload_processor.py  # Pattern reference for YouTube upload flow
```

---

## Tasks

### 1. HighlightCompilationTask

- [ ] Create `video_grouper/task_processors/tasks/clips/highlight_compilation_task.py`
- [ ] Extend `BaseTask` as `@dataclass(unsafe_hash=True)`:
  - `highlight_id: str` — highlight reel UUID
  - `title: str` — reel title
  - `player_name: str | None`
  - `game_session_id: str | None`
  - `clip_storage_urls: list[str]` — ordered list of clip URLs to concatenate
  - `clip_local_paths: list[str]` — local paths if clips exist locally
  - `output_dir: str` — where to save the compiled reel
- [ ] `queue_type` → `QueueType.CLIPS`
- [ ] `task_type` → `"highlight_compilation"`
- [ ] `get_item_path()` → `f"highlight_{highlight_id}.mp4"`
- [ ] `serialize()` / `deserialize()`
- [ ] `execute()`:
  1. Create temp directory for downloaded clips (if not local)
  2. For each clip: use local path if available, else download from Supabase Storage
  3. Create FFmpeg concat file list (text file with `file '/path/to/clip.mp4'` lines)
  4. Call `combine_videos(file_list_path, output_path)`
  5. Clean up temp files
  6. Return True on success
- [ ] Register in `register_tasks.py`

### 2. Extend ClipDiscoveryProcessor for highlights

- [ ] In `discover_work()`, add a second discovery pass:
  1. Call `api_client.get_pending_highlights()` → list of pending reels
  2. For each pending reel:
     a. Call `api_client.get_highlight_clips(highlight_id)` → list of clips
     b. Check all clips have status="ready"
     c. If all ready: collect clip URLs/paths, queue HighlightCompilationTask
     d. If some clips still pending: skip (will retry next poll)
     e. If any clips failed: call `api_client.update_highlight(id, status="failed")`

### 3. Extend ClipProcessor for highlights

- [ ] Add handling for `HighlightCompilationTask` in `process_item()`:
  1. Execute the task (FFmpeg concat)
  2. Upload reel to Supabase Storage (`highlight-reels/{highlight_id}.mp4`)
  3. Upload reel to YouTube (if credentials configured):
     a. Use existing `YouTubeUploader` class
     b. Title: reel title, description: player name + game date
     c. Add to "Highlights" playlist (configurable)
  4. Call `api_client.update_highlight(id, status="ready", storage_url=url)`
  5. Send NTFY notification (if configured)
  6. On failure: call `api_client.update_highlight(id, status="failed")`
- [ ] Differentiate between ClipExtractionTask and HighlightCompilationTask
  via `isinstance()` or `task_type` check

### 4. NTFY notification on reel ready

- [ ] Send NTFY notification when a highlight reel is marked "ready"
- [ ] Notification content:
  - Title: "Highlight Reel Ready"
  - Message: "{player_name}'s highlights are ready to watch"
  - Action: "View" button linking to the storage URL
- [ ] Only send if NTFY is configured (check config)
- [ ] Reuse existing `NtfyAPI.send_notification()` — no interactive flow needed

### 5. YouTube upload for highlight reels

- [ ] Reuse existing `YouTubeUploader` from `utils/youtube_upload.py`
- [ ] Upload highlight reel to YouTube after compilation:
  - Title: highlight reel title
  - Description: player name, game date, team info
  - Playlist: configurable "Highlights" playlist name
- [ ] Gated by config: only upload if YouTube credentials exist and are valid
- [ ] On failure: log warning, don't fail the whole task (reel is still in Storage)
- [ ] Note: youtube_video_id is NOT stored in the API — YouTube upload is
  a best-effort delivery mechanism, not tracked in the database

### 6. Supabase Storage download helper

- [ ] Use `StorageUploader.download_file()` from SC-1 for downloading clips
  that aren't available locally (e.g., clips from a different machine)
- [ ] Prefer local paths when available (faster, no network)

### 7. Supabase Storage bucket for highlights

- [ ] Document bucket creation: `highlight-reels`
- [ ] Path pattern: `{highlight_id}.mp4`
- [ ] Public access for authenticated users

### 8. Unit tests

- [ ] Test HighlightCompilationTask serialize/deserialize
- [ ] Test HighlightCompilationTask.execute() with mocked combine_videos
- [ ] Test highlight discovery (all clips ready → queue task)
- [ ] Test highlight discovery (some clips pending → skip)
- [ ] Test highlight discovery (some clips failed → mark reel failed via API)
- [ ] Test ClipProcessor handling of HighlightCompilationTask (upload + API update)
- [ ] Test NTFY notification sent on reel ready
- [ ] Test YouTube upload gating (disabled when no credentials)
- [ ] Test YouTube upload called when configured

---

## Acceptance Criteria

- Pending highlight reels are discovered via the API
- Reel compilation produces a valid MP4 from concatenated clips
- Reels are uploaded to Supabase Storage with accessible URLs
- Reels are uploaded to YouTube (when configured), same as existing video uploads
- API is called to update highlight reel status and storage_url
- NTFY push notification sent when reel is ready
- Failed compilations are marked as "failed" via API without blocking the pipeline
- Existing clip generation (SC-3) and video pipeline are not disrupted

---

## Decisions Log

### 2026-12-03: clips from game videos Soccer-Cam didn't record

A manual reel can include clips from a game video on another site (YouTube,
Veo, Hudl, Trace, ...). Video processing stays on the user's machine, and
**Soccer-Cam never downloads those videos**:

- **Import, don't download.** The user downloads the game video with the site's
  own download feature and imports the file on the local `/imports` page
  (`video_grouper/web/video_imports_page.py`). Soccer-Cam copies it to
  `<storage>/imports/<video_id>.mp4` (`video_grouper/utils/video_imports.py`):
  staged under a unique `.part` name and renamed over any earlier import only
  once TTT accepts it, so a half copy is never used and a refused replacement
  leaves the working one. MP4-family files only (`.mp4`, `.m4v`, `.mov`);
  network paths are refused. It reports the import to TTT (`POST /api/internal/video-imports`, with the file's
  length and an offset). TTT refuses a file shorter than the clips on that
  video ("a different or shortened video"), and the local copy is then removed.
- **Where clips come from.** For a manual reel the work source asks
  `GET /api/internal/highlights/{id}/clip-sources?machine_id=`; each clip is
  `kind: soccer_cam` (a recording, as before) or `kind: external` (cut from this
  install's import, at `t + offset_seconds`). A server without that endpoint
  (404) gets the old game-clips list. The poll and claim send
  `external_sources`, so the server knows this install can cut such clips.
- **Timeline.** A download may not share the online player's timeline, and no
  provider documents whether it does. Rather than guess, the import records an
  offset (0 by default): a moment at `t` on the link is at `t + offset` in the
  file. The length check at import, and again at render (2 s tolerance), catches
  a wrong or cut-down file; a cut whose source stops more than 1 s short of the
  clip's end fails rather than padding with a frozen frame.
- **Left out, not failed.** An external clip with no import, an import too short
  for it, or one that fails to cut is left out of the render, and the reasons
  go back with the completed reel (`unrenderable_reason`, first 500 chars). A
  reel whose clips are all left out before the claim (no import, or outside the
  file) is reported as blocked and not claimed; one whose every cut then fails
  (a file that looked fine but doesn't decode) is claimed already, so it fails,
  with the reasons as its error. The
  missing-import reason starts "Import the video for <date> vs <opponent>"; TTT
  matches that and points the user at the reel page's download instructions.
- **One format.** Clips from other sources differ in frame size, frame rate and
  audio, and `combine_videos` stream-copies. A reel with any external clip
  re-encodes every clip with PyAV (`normalise_clip` in `utils/ffmpeg_utils.py`)
  to the first clip's frame size (at most 1080 high), letterboxed, 30 fps
  H.264 yuv420p with no B-frames (so each clip starts at DTS 0 and the join
  leaves no gap at a seam), and 48 kHz stereo AAC placed on the clip's own
  timeline (a late or gappy source track keeps its timing; silence for a silent
  source) and ending with the video. Clip times count from the start of the
  file's timeline, not timestamp 0. A reel of Soccer-Cam footage only is
  stream-copied as before. Known, not changed here: the join adds about 6 ms of
  audio per clip from AAC frame padding (measured: 149 ms over 24 clips), as it
  does for any reel.
