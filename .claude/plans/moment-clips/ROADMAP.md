# Moment Clips — Soccer-Cam Integration

Add moment-tag clip generation and highlight compilation to the soccer-cam
video pipeline. When users tag moments during a game (via the team-tech-tools
mobile app), this pipeline converts those wall-clock timestamps into 30-second
video clips and optionally compiles them into highlight reels.

**Started**: 2026-02-28
**Last updated**: 2026-12-03
**Depends on**: team-tech-tools `feature/moment-tagging` branch (DB schema, API)

> **2026-12-03:** manual reels can include clips from game videos on other sites, cut from a file
> the user downloaded and imported on the `/imports` page (Soccer-Cam never downloads them). See
> the phase 4 decisions log.

> **Checked 2026-11-28.** Since the reconciliation below: #150 moved highlight reels onto the broadcast
> view and off the untrimmed `combined.mp4`; #160 moved the reel and clip-request processors onto the
> `IWorkSource` port. **Fixed 2026-11-28 (#175):** clip requests are cut from the trimmed game video
> (the finished broadcast, else `<slug>-raw.mp4`) and no longer fall back to the untrimmed
> `combined.mp4`; a request for a game with no trimmed video yet stays pending. **Fixed 2026-11-28:**
> moment clips are cut from the finished broadcast when there is one, and tags on a game that has
> finished processing (including ones that arrive after the upload) become clips; which status cuts
> from which file is in `training/docs/DECISIONS.md`, "moment clips are cut for finished games".
> Still open: if a tag's offset is saved and its clip record then fails to be created, that tag gets
> no clip (it is logged; recovering it needs server support).
> The "endpoints needed" table further down predates all of this and is historical.

> **Reconciled 2026-07-03:** all four phases are **DONE and shipped on `main`** — the
> `NOT STARTED` statuses below were stale. The moment-clip discovery/offsets loop was
> verified end-to-end against a local TTT stack this session (matcher → `/api/internal/moment-tags`
> offset PATCH → `moment_clips` create → real ffmpeg extract → clip `ready`). The one endpoint drift
> to note: the worker tag-offset write is **`PATCH /api/internal/moment-tags/{id}`** (moved under the
> `/api/internal/*` worker namespace), not `PATCH /api/moment-tags/{id}` as the "endpoints needed"
> table below originally listed.

---

## Phase Overview

| # | Phase | Status | Target |
|---|-------|--------|--------|
| 1 | [API Client](phase-1-api-client.md) | DONE | `video_grouper/api_integrations/moment_api_client.py` — HTTP client for team-tech-tools API |
| 2 | [Timestamp Matching](phase-2-timestamp-matching.md) | DONE | `video_grouper/task_processors/services/timestamp_matcher.py` — wall-clock → video offset |
| 3 | [Clip Generation](phase-3-clip-generation.md) | DONE | `video_grouper/task_processors/{clip_discovery_processor,clip_processor}.py` + `tasks/clips/clip_extraction_task.py` |
| 4 | [Highlight Compilation](phase-4-highlight-compilation.md) | DONE | `video_grouper/task_processors/highlight_reel_processor.py` + `tasks/{clips/highlight_compilation_task,ttt/highlight_reel_task}.py` |

### Status key

- `NOT STARTED` — no work begun
- `IN PROGRESS` — active development
- `BLOCKED` — waiting on prerequisite or decision
- `DONE` — shipped and verified

---

## Dependency Graph

```
SC-1 (API client) ──> HTTP calls to team-tech-tools + Supabase Storage uploads
  └─> SC-2 (timestamp matching) ──> pure algorithm, needs RecordingFile data
        └─> SC-3 (clip generation) ──> ClipDiscovery + ClipProcessor pipeline
              └─> SC-4 (highlight compilation) ──> FFmpeg concat + NTFY + YouTube
```

Phases are strictly sequential. SC-1 introduces the API client infrastructure
that all subsequent phases depend on. SC-2 is a pure algorithm with no pipeline
changes. SC-3 adds new processors to the pipeline. SC-4 extends SC-3.

---

## Architecture Decision: API-Only (No Direct DB)

Soccer-cam does NOT connect to the Supabase database directly. All database
operations go through the team-tech-tools REST API. This keeps:
- DB schema knowledge centralized in team-tech-tools
- RLS and auth logic in one place
- Soccer-cam as a pure video processing pipeline

The only direct Supabase interaction is **Storage uploads** — video files are
too large (10-100MB+) to proxy through a Vercel serverless function.

---

## Cross-Repo Dependencies

### team-tech-tools API endpoints needed (must be added first)

These endpoints do NOT exist yet and must be created on the
`feature/moment-tagging` branch before soccer-cam can use them:

| Endpoint | Purpose |
|----------|---------|
| `GET /api/game-sessions?recording_group_dir=X` | Find game session by directory name |
| `GET /api/moment-tags?game_session_id=X&pending_offset=true` | Fetch tags needing offset calculation |
| `PATCH /api/moment-tags/{id}` | Update tag's video_offset_seconds |
| `POST /api/moment-clips` | Create a moment clip row |
| `PATCH /api/moment-clips/{id}` | Update clip status + storage_url |
| `GET /api/highlights?status=pending` | List pending highlight reels |
| `GET /api/highlights/{id}/clips` | Get clips linked to a highlight reel |
| `PATCH /api/highlights/{id}` | Update highlight reel status + storage_url |

### Already exists in team-tech-tools

| Endpoint | Purpose |
|----------|---------|
| `GET /api/game-sessions` | List game sessions (by team_id, status) |
| `GET /api/moment-tags` | List tags (by game_session_id, player_id) |
| `GET /api/moment-clips` | List clips (by game_session_id, player_id, status) |
| `GET /api/highlights` | List highlight reels (by player_id, game_session_id) |

---

## How to Use These Plans

1. **Starting a phase**: Update the status table above and the phase doc header.
2. **Completing a task**: Check the box in the phase doc and note the date.
3. **Decisions**: Record them inline in the phase doc under "Decisions Log".
4. **Scope changes**: Update the phase doc and note the reason.
