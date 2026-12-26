"""Place each person's tags by the tune their phone played next to the camera.

Someone who presses Sync in Moment Tagger next to the camera hears a short tune, and
the camera records it. Before a game's tagged moments are cut, this listens for those
tunes in the untrimmed recording and tells the server how far the phone's clock and the
camera's are apart. The sound stays on this computer; only times are sent.

``av`` is imported where it is used: the tray's bundle does not have it.
"""

import asyncio
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import numpy as np

from video_grouper.api_integrations.moment_api_client import MomentApiClient
from video_grouper.integrations.ttt_recording_time import playback_spans
from video_grouper.models import RecordingFile
from video_grouper.task_processors.recording_locator import find_combined_video
from video_grouper.utils.recording_timeline import PlaybackSpan, camera_spans
from video_grouper.utils.sync_tune import (
    RATE,
    Press,
    find_tunes,
    parse_tune,
    tone_levels,
)

logger = logging.getLogger(__name__)

# How far the camera's clock may be off. The server ties tags to a recording whose clock
# is up to five minutes off, so a tune further away is never this game's.
CLOCK_WINDOW_SECONDS = 6 * 60.0
# A recording's sound can jitter against its timestamps by some hundredths of a second.
# A bigger difference is a real hole (or overlap) and is evened out.
_HOLE_SECONDS = 0.5


def read_sound(path: str, start: float, end: float) -> Iterator[np.ndarray] | None:
    """The video's sound from ``start`` to ``end`` seconds as 16-bit mono at ``RATE``,
    silent where there is none; None when the video has no sound track."""
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            return None
    return _pieces(path, start, end)


def _pieces(path: str, start: float, end: float) -> Iterator[np.ndarray]:
    import av

    done, total = 0, round((end - start) * RATE)  # samples handed over, and wanted

    with av.open(path) as container:
        stream = container.streams.audio[0]
        container.seek(int(max(0.0, start - 1) * av.time_base))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)

        def frames() -> Iterator[av.AudioFrame]:
            for packet in container.demux(stream):
                try:
                    decoded = packet.decode()
                except av.error.InvalidDataError:
                    continue  # one damaged packet: a short silence
                for frame in decoded:
                    yield from resampler.resample(frame)

        for frame in frames():
            sound = frame.to_ndarray().reshape(-1)
            if frame.time is not None:
                at = round((frame.time - start) * RATE)
                if abs(at - done) > _HOLE_SECONDS * RATE or done == 0:
                    if at > done:
                        silence = min(at, total) - done
                        yield np.zeros(silence, np.int16)
                        done += silence
                    else:
                        sound = sound[done - at :]
            sound = sound[: total - done]
            if len(sound):
                yield sound
                done += len(sound)
            if done >= total:
                return


def _seconds(value: str) -> float:
    moment = datetime.fromisoformat(value)
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp()


def _phone_time(anchor: dict[str, Any]) -> float:
    """When the tune began, by the phone's clock and its measured error."""
    return (
        _seconds(anchor["device_timestamp"])
        - (anchor.get("device_clock_offset_ms") or 0.0) / 1000
    )


def _listen(
    video: str, spans: list[PlaybackSpan], presses: list[Press]
) -> list[tuple[float, float] | None] | None:
    """(seconds into the video, camera clock) of each press's tune, or None for each that
    wasn't found; None in all when there is no sound to listen to."""
    starts = [_seconds(span["wall_start"]) for span in spans]
    times = [press.phone_time for press in presses]
    parts = []
    for span, wall in zip(spans, starts, strict=True):
        first = max(wall, min(times) - CLOCK_WINDOW_SECONDS)
        last = min(wall + span["duration"], max(times) + CLOCK_WINDOW_SECONDS)
        if last > first:
            parts.append(
                (span["video_start"] + first - wall, span["video_start"] + last - wall)
            )
    if not parts:
        return [None] * len(presses)
    begin, end = min(p[0] for p in parts), max(p[1] for p in parts)
    sound = read_sound(video, begin, end)
    if sound is None:
        return None

    def camera_clock(at: float) -> float | None:
        for span, wall in zip(spans, starts, strict=True):
            into = begin + at - span["video_start"]
            if 0 <= into < span["duration"]:
                return wall + into
        return None

    found = find_tunes(tone_levels(sound), presses, camera_clock, CLOCK_WINDOW_SECONDS)
    result: list[tuple[float, float] | None] = []
    for at in found:
        clock = camera_clock(at) if at is not None else None
        result.append(
            (begin + at, clock) if at is not None and clock is not None else None
        )
    return result


class SyncTunes:
    """Finds the tunes of a recording's Sync presses and reports them, each once."""

    def __init__(self, api_client: MomentApiClient, camera_timezone: str) -> None:
        self._api = api_client
        self._timezone = camera_timezone
        # Presses whose sound could not be read here: not tried again until a restart.
        self._unreadable: set[str] = set()

    async def report(
        self,
        game_session_id: str,
        group_dir: str,
        recording_files: list[RecordingFile],
    ) -> None:
        """Never raises: without an answer the tags keep the time they have today."""
        try:
            await self._report(game_session_id, group_dir, recording_files)
        except Exception:
            logger.exception("SYNC_TUNES: could not listen for tunes in %s", group_dir)

    async def _report(
        self,
        game_session_id: str,
        group_dir: str,
        recording_files: list[RecordingFile],
    ) -> None:
        anchors = [
            (anchor, Press(tune, _phone_time(anchor)))
            for anchor in await self._api.get_sync_presses(game_session_id)
            if (tune := parse_tune(anchor.get("chirp_pattern")))
        ]
        waiting = {
            anchor["id"]
            for anchor, _ in anchors
            if anchor.get("status") == "pending"
            and anchor["id"] not in self._unreadable
        }
        if not waiting:
            return
        video = find_combined_video(group_dir)
        spans = (
            playback_spans(camera_spans(video, recording_files), self._timezone)
            if video
            else []
        )
        if not video or not spans:
            return
        # All of them, also those reported before: together they tell the clocks apart.
        try:
            places = await asyncio.to_thread(
                _listen, video, spans, [press for _, press in anchors]
            )
        except Exception:
            # Reading it takes a while, so not again at every check.
            self._unreadable |= waiting
            logger.exception("SYNC_TUNES: can't listen to %s", video)
            return
        if places is None:
            logger.info("SYNC_TUNES: %s has no sound", video)
            places = [None] * len(anchors)
        for (anchor, press), place in zip(anchors, places, strict=True):
            if anchor["id"] not in waiting:
                continue
            if place is None:
                await self._api.update_sync_press(anchor["id"], status="failed")
                continue
            at, clock = place
            await self._api.update_sync_press(
                anchor["id"],
                status="detected",
                detected_at_video_time=round(at, 3),
                computed_offset_ms=round((press.phone_time - clock) * 1000, 1),
            )
        logger.info(
            "SYNC_TUNES: found %d of %d tunes in %s",
            sum(place is not None for place in places),
            len(places),
            group_dir,
        )
