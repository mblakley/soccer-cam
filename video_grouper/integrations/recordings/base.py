"""IRecordingSink: where soccer-cam reports what happens to a recording.

Remote reporting is best-effort. A sink may require a local publication
checkpoint before the pipeline can reclaim a recording's files.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from video_grouper.integrations.registry import Provider
from video_grouper.utils.recording_timeline import UploadSpans


class PublicationSaveError(Exception):
    """Local publication metadata could not be saved for retry."""


@dataclass(frozen=True)
class StepReport:
    """One processing step's state for a recording (download, combine, upload,
    a pipeline step, ...)."""

    step_id: str
    step_type: str
    label: str
    status: str  # pending | running | completed | failed | skipped
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None
    config: dict[str, Any] | None = None
    artifacts: dict[str, Any] | None = None
    pipeline_preset: str | None = None


class IRecordingSink(Provider, ABC):
    @abstractmethod
    async def recording_found(
        self, group_dir: str, files: list[Any], camera: str | None = None
    ) -> None:
        """New camera files were discovered for ``group_dir`` (by ``camera``,
        the camera's name, when known)."""

    @abstractmethod
    async def progress(self, group_dir: str, report: StepReport) -> bool | None:
        """A processing step changed state. Returns True when the destination
        took the report, False when it did not (it may later: e.g. not signed
        in, or the request failed), None when there is nowhere to send it."""

    @abstractmethod
    async def published(
        self,
        group_dir: str,
        video_url: str | None,
        recorded_at: datetime,
        full_field_video_url: str | None = None,
        playback_spans: UploadSpans | None = None,
    ) -> bool | None:
        """The game's videos are online: ``video_url`` is the processed (ball-
        following) video and ``full_field_video_url`` the trimmed full-field
        video. Either may be None (a recording that wasn't processed has only
        the full-field video), never both. Raises PublicationSaveError if a
        required checkpoint could not be saved locally. True when the
        publication was sent, or saved to be delivered; False when it was not
        sent but may be later (e.g. not signed in, no team chosen yet); None
        when this sink never takes it (no destination, or a recording it
        cannot attach), so there is nothing to send again."""

    async def retry_publications(self) -> None:
        """Deliver any saved publication reports that are still pending."""

    async def prepare_publication(self, group_dir: str) -> bool:
        """Whether this recording is ready to leave the local storage."""
        from video_grouper.models import MatchInfo

        path = Path(group_dir) / "match_info.ini"
        match = MatchInfo.from_file(str(path)) if path.is_file() else None
        return not (match and (match.full_capture or match.ttt_team_id))

    async def team_game(self, group_dir: str) -> bool:
        """True when this recording is linked to a scheduled game of the
        install's team at this sink, so its full-game videos are shared with
        that team (and use ``[YOUTUBE] team_game_privacy``). Called after
        ``prepare_publication`` returned True. False by default."""
        return False

    def recording_ref(self, group_dir: str) -> str | None:
        """The sink's own id for this recording, if it has one: kept so a
        later report (video_unavailable) still reaches it after the group's
        folder is archived. None by default."""
        return None

    async def video_unavailable(
        self,
        group_dir: str,
        video_url: str,
        reason: str,
        *,
        recording_ref: str | None = None,
    ) -> bool:
        """A video already published for the recording no longer plays
        (YouTube blocked it). Publishing it again (``published``) undoes it.
        True iff the sink recorded it. Not supported by default."""
        return False

    async def video_available(
        self, group_dir: str, video_url: str, *, recording_ref: str | None = None
    ) -> bool:
        """A video reported unavailable plays again (the claim was released):
        undo ``video_unavailable``. True iff the sink recorded it."""
        return False

    @abstractmethod
    async def phases(self, group_dir: str, payload: dict[str, Any]) -> bool:
        """The game's phase boundaries (``{times:{kickoff,...}, ok, source}``).
        True iff the sink recorded them."""

    @abstractmethod
    async def phase_verified(self, group_dir: str, phase: str, verdict: str) -> bool:
        """A person confirmed (``correct``) or rejected (``not_correct``) one
        phase boundary. True iff the sink recorded it."""
