"""In-memory IRecordingSink that records every report, for tests. Not registered."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from video_grouper.utils.recording_timeline import UploadSpans

from .base import FieldLook, IRecordingSink, StepReport


class FakeRecordingSink(IRecordingSink):
    name = "fake"

    def __init__(self, accept_phases: bool = True):
        self.found: list[tuple[str, list[Any]]] = []
        self.found_by_camera: list[str | None] = []
        self.steps: list[tuple[str, StepReport]] = []
        self.published_videos: list[tuple[str, str | None, datetime]] = []
        # The full_field_video_url of each published() call, in step with it.
        self.full_field_videos: list[str | None] = []
        self.phase_payloads: list[tuple[str, dict[str, Any]]] = []
        self.verdicts: list[tuple[str, str, str]] = []
        # (group_dir, video_url, reason, recording_ref) per video_unavailable().
        self.unavailable: list[tuple[str, str, str, str | None]] = []
        self.refs: dict[str, str] = {}
        # (group_dir, video_url, recording_ref) per video_available().
        self.available: list[tuple[str, str, str | None]] = []
        # (look, picture) per field(), and what it answers.
        self.fields: list[tuple[FieldLook, bytes | None]] = []
        self.field_wait: int | None = 0
        self._accept_phases = accept_phases
        # Groups team_game() answers True for.
        self.team_games: set[str] = set()
        # What progress() answers (False: the report was recorded but, like a
        # failed send to TTT, not delivered).
        self.progress_delivered: bool | None = True

    @classmethod
    def from_context(cls, context) -> None:
        return None

    async def recording_found(
        self, group_dir: str, files: list[Any], camera: str | None = None
    ) -> None:
        self.found.append((group_dir, list(files)))
        self.found_by_camera.append(camera)

    async def progress(self, group_dir: str, report: StepReport) -> bool | None:
        self.steps.append((group_dir, report))
        return self.progress_delivered

    async def published(
        self,
        group_dir: str,
        video_url: str | None,
        recorded_at: datetime,
        full_field_video_url: str | None = None,
        playback_spans: UploadSpans | None = None,
    ) -> bool | None:
        self.published_videos.append((group_dir, video_url, recorded_at))
        self.full_field_videos.append(full_field_video_url)
        return True

    async def field(
        self, group_dir: str, look: FieldLook, picture: Callable[[], bytes] | None
    ) -> int | None:
        self.fields.append((look, picture() if picture else None))
        return self.field_wait

    async def team_game(self, group_dir: str) -> bool:
        return group_dir in self.team_games

    def recording_ref(self, group_dir: str) -> str | None:
        return self.refs.get(group_dir)

    async def video_unavailable(
        self,
        group_dir: str,
        video_url: str,
        reason: str,
        *,
        recording_ref: str | None = None,
    ) -> bool:
        self.unavailable.append((group_dir, video_url, reason, recording_ref))
        return True

    async def video_available(
        self, group_dir: str, video_url: str, *, recording_ref: str | None = None
    ) -> bool:
        self.available.append((group_dir, video_url, recording_ref))
        return True

    async def phases(self, group_dir: str, payload: dict[str, Any]) -> bool:
        self.phase_payloads.append((group_dir, payload))
        return self._accept_phases

    async def phase_verified(self, group_dir: str, phase: str, verdict: str) -> bool:
        self.verdicts.append((group_dir, phase, verdict))
        return self._accept_phases

    def step_statuses(self, group_dir: str | None = None) -> list[tuple[str, str]]:
        """(step_id, status) pairs in report order, optionally for one group."""
        return [
            (r.step_id, r.status)
            for g, r in self.steps
            if group_dir is None or g == group_dir
        ]
