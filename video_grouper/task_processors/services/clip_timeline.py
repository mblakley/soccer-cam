"""Where in a game's video a moment is, from the time of day it was tagged."""

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from video_grouper.integrations.ttt_recording_time import playback_spans
from video_grouper.models import MatchInfo, RecordingFile
from video_grouper.task_processors.recording_locator import find_combined_video
from video_grouper.utils.ffmpeg_utils import get_video_stream_timing
from video_grouper.utils.recording_timeline import (
    CameraSpan,
    PlaybackSpan,
    camera_spans,
    match_playback_span,
)

from ..tasks.clips.clip_extraction_task import source_version
from .timestamp_matcher import compute_combined_offset, compute_trimmed_offset

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClipTimeline:
    recording_files: list[RecordingFile]
    camera_timezone: str
    requested_trim: str
    video_origin: float
    video_duration: float
    clip_camera_spans: list[CameraSpan]
    clip_spans: list[PlaybackSpan]
    combined_spans_by_file: dict[str, list[PlaybackSpan]]
    source_stamp: tuple[int, ...]

    def offsets(self, tagged_at: datetime) -> tuple[float, float, float] | None:
        """Return the combined offset, playback position, and cutter position."""
        trimmed: float | None
        center: float | None
        if self.clip_spans:
            match = match_playback_span(tagged_at, self.clip_spans)
            if match is None:
                return None
            index, trimmed = match
            file_name = self.clip_camera_spans[index]["file_name"]
            combined_spans = self.combined_spans_by_file.get(file_name)
            if combined_spans:
                combined_match = match_playback_span(tagged_at, combined_spans)
                combined = combined_match[1] if combined_match is not None else None
            else:
                combined = compute_combined_offset(
                    tagged_at,
                    self.recording_files,
                    self.camera_timezone,
                    source_file=file_name,
                )
            # The sidecar uses muxed PTS. The cutter starts at the first video frame.
            center = trimmed - self.video_origin
        else:
            combined = compute_combined_offset(
                tagged_at, self.recording_files, self.camera_timezone
            )
            trimmed = (
                compute_trimmed_offset(combined, self.requested_trim)
                if combined is not None
                else None
            )
            center = trimmed
        if (
            combined is None
            or trimmed is None
            or center is None
            or not 0 <= center < self.video_duration
        ):
            return None
        return combined, trimmed, center


def recording_files_of(state_data: dict[str, Any]) -> list[RecordingFile]:
    """The camera files named in a recording's state.json."""
    result = []
    for file_data in state_data.get("files", {}).values():
        try:
            result.append(RecordingFile.from_dict(file_data))
        except Exception as e:
            logger.debug("Could not parse recording file: %s", e)
    return result


async def read_clip_timeline(
    group_dir: str,
    recording_files: list[RecordingFile],
    clip_source: str,
    source_stamp: tuple[int, int, int] | None,
    camera_tz: str,
) -> ClipTimeline | None:
    """The timeline of the video that clips are cut from, None when it can't be read
    or isn't *source_stamp* any more.

    Clips come from the broadcast (ball-following) view once it has finished
    rendering from this trim (decided 2026-11-26, training/docs/DECISIONS.md), else
    from the trimmed full-field video. Same timeline either way. Never combined.mp4
    (untrimmed)."""
    # Match info for the trim offset. Read only: get_or_create would write
    # a blank match_info.ini into a group whose files are being archived.
    match_info = MatchInfo.from_file(os.path.join(group_dir, "match_info.ini"))
    timing = await get_video_stream_timing(clip_source)
    if source_stamp is None or timing is None:
        return None
    clip_camera_spans = camera_spans(clip_source, recording_files)
    clip_spans = playback_spans(clip_camera_spans, camera_tz)
    combined_path = find_combined_video(group_dir) if clip_spans else None
    combined_spans_by_file: dict[str, list[PlaybackSpan]] = {}
    if combined_path:
        combined_camera_spans = camera_spans(combined_path, recording_files)
        for camera_span, span in zip(
            combined_camera_spans,
            playback_spans(combined_camera_spans, camera_tz),
            strict=False,
        ):
            combined_spans_by_file.setdefault(camera_span["file_name"], []).append(span)
    origin, duration = timing
    if source_version(clip_source) != source_stamp:
        return None
    return ClipTimeline(
        recording_files,
        camera_tz,
        match_info.get_start_offset() if match_info else "",
        origin,
        duration,
        clip_camera_spans,
        clip_spans,
        combined_spans_by_file,
        source_stamp,
    )
