# CLAUDE.md

Soccer-cam (`video-grouper`) downloads, processes, and uploads soccer game videos from IP cameras (Dahua, Reolink). Runs as a Windows service or Linux/Docker Python process hosting a loopback FastAPI dashboard on port `8765` (`/config`, `/setup/*`); Windows adds a small PyQt6 tray icon when `[BALL_TRACKING].provider = autocam_gui`.

**Reference docs (read on demand):**
- Pipeline, build/run/test commands, integrations, fixtures â†’ `docs/ARCHITECTURE.md` and `docs/DEVELOPMENT.md`
- Training pipeline, GPU server storage (`F:/D:/G:`, never `C:` for temp), worker deploys â†’ `.claude/rules/training.md` (auto-loads for `training/`)
- Web UI tokens/design system â†’ `docs/UI-DESIGN.md`
- Camera firmware work lives in `https://github.com/mblakley/reolink-duo3-tweaks`.

## Hard Rules

1. **Automated guards must hard-fail** (non-zero exit, refuse to proceed) â€” never warn and continue when inputs violate operator intent.
2. **Rotated games (read before writing ANY video decode):**
   - ~8 of 103 games store upside-down pixels + display-matrix `rotation=-180`. `cv2` applies it; **PyAV and ffmpeg-libav ignore it**.
   - Canonical source: `game.json` `video_rotation` (`0` or `-180`). Never derive from `orientation` or `needs_flip` (`training/docs/DECISIONS.md` 2026-06-26, 2026-12-06).
   - Helper: `video_grouper/utils/video_rotation.py` (`frame_rotation`, `apply_display_rotation`, `refuse_rotated`, `RotatedVideoError`). `video_grouper/` must not import from `training/`.
   - Every PyAV decode path MUST apply rotation (`training.data_prep.segment_decode.iter_frames_from_segments` or `apply_display_rotation`) or refuse via `refuse_rotated`. `tests/test_decode_rotation_guard.py` enforces classification of every `av.open(`.
3. **Game IDs:** `{team}__{YYYY.MM.DD}_vs_{opponent}_{location}` (or `{team}__{YYYY.MM.DD}_{Tournament_Name}`) â€” lowercase `flash`/`heat`, `__` after team, `_` between words, no spaces/dashes/parens. Source of truth: `F:/training_data/game_registry.json`.
4. **File organization:** No one-off scripts or temp files in the repo (run inline via `uv run python -c` or put in `/tmp`). Prefer editing existing modules; delete superseded scaffolding in the same session.
5. **Web UI:** Assemble pages via `video_grouper/web/chrome.py` and `video_grouper/web/static/soccer-cam.css` (no page-level `<style>` token overrides). Preview with `uv run python -m video_grouper.web.preview`; gate with `uv run pytest tests/web/test_design_system.py`.

## Verification Gates (matches CI â€” run `/verify` or `/verify-app`)

Package manager: `uv` (Python 3.13, ruff double quotes, `asyncio_mode = "strict"`).

```bash
uv run ruff check
uv run ruff format --check
uv run mypy video_grouper/
uv run pytest -m "not integration and not e2e" -n auto
# UI work: uv run pytest tests/web/test_design_system.py
```

## Documentation Rules (`training/docs/`)

Project state lives in committed docs, **never** Claude memory (memory = user preferences only):
- `STATUS.md` (read before starting; update start/end of session)
- `DECISIONS.md` (permanent â€” never delete; add a new dated entry if reversed)
- `EXPERIMENTS.md` (check failed experiments before retrying; update after significant runs)
- `GAMES.md` (per-game observations) Â· `ROADMAP.md` (high-level checkboxes with dates)
- Date every entry, commit docs with code, and don't log operational chores.

## Delivery, Public Repo & History

- **Use `/deliver <change>`** (`.claude/skills/deliver/SKILL.md`): fresh worktree off `origin/main` â†’ plan â†’ implement + tests â†’ local gates â†’ `/code-review` + `rules-reviewer` â†’ docs in same PR â†’ PR â†’ green CI â†’ `gh pr merge <n> --squash` (keep branch) â†’ verify where it runs (server `git pull` + sustained output / camera / installer) â†’ remove worktree.
- **Worktrees:** `git fetch origin && git worktree add -b <type>/<name> ../soccer-cam-<name> origin/main`. Hooks (`.claude/hooks/`) block commits on `main` or primary checkout, auto-format `.py`, and catch stranded work.
- **Public repository:** Describe changes purely by what they do â€” no private planning, other repos' internal trackers, business/pricing/strategy, or undocumented RE material. Project is always released (no "launch"). Label provenance: "human-set" for human placements, exact description for human-reviewed hints, "labels from a reference model" for machine targets (do not name third-party models or generation mechanics).
- **History:** Rewritten on 2026-11-28 â€” never push pre-2026-11-28 commits or use older clones without hard-resetting/re-cloning.
