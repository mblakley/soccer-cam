"""ClipDiscoveryProcessor: which recordings have their tagged moments cut, from
which file, and that a tag becomes a clip exactly once.

The moment API is a small in-memory fake that behaves like the real one where
it matters here: a tag is "pending" until its video offset has been written.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import av
import pytest

from video_grouper.integrations.device_link import RemoteChanges
from video_grouper.integrations.ttt_recording_time import playback_spans
from video_grouper.models import MatchInfo
from video_grouper.task_processors.clip_discovery_processor import (
    ClipDiscoveryProcessor,
)
from video_grouper.task_processors.clip_processor import ClipProcessor
from video_grouper.task_processors.register_tasks import register_service_tasks
from video_grouper.task_processors.services.clip_timeline import recording_files_of
from video_grouper.utils.ffmpeg_utils import combine_videos, trim_video
from video_grouper.utils.paths import get_trimmed_video_path
from video_grouper.utils.recording_timeline import (
    camera_spans,
    match_playback_span,
    save_media_spans,
)

GROUP = "2026.07.01-10.00.00"
SESSION = "gs-1"
# The recording runs 10:00-11:30 camera time (America/New_York, UTC-4 in July)
# and the trim starts 5 minutes in. A tag at 10:10 is 600 s into combined.mp4
# and 300 s into the trimmed video.
TAG_AT_10_10 = "2026-07-01T14:10:00+00:00"
TAG_BEFORE_KICKOFF = "2026-07-01T14:02:00+00:00"  # 10:02, trimmed off
TAG_NEXT_DAY = "2026-07-02T14:10:00+00:00"  # not in this recording


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    """These tests stage real files; conftest's version fakes os.path.exists."""
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg(request, monkeypatch):
    """Most tests exercise discovery with placeholder files."""
    if (
        request.node.name
        != "test_late_clip_uses_the_published_timeline_and_ends_with_the_video"
    ):

        async def video_timing(_path):
            return 0.0, 5100.0

        monkeypatch.setattr(
            "video_grouper.task_processors.services.clip_timeline.get_video_stream_timing",
            video_timing,
        )
    yield None


class FakeMomentApi:
    """Sessions by directory name, tags, and the clips created for them."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict] = {GROUP: {"id": SESSION}}
        self.tags: dict[str, dict] = {}
        self.clips: list[dict] = []
        self.calls: list[str] = []
        self.fail_offset_writes = 0  # this many update_tag_offset calls fail
        self.offset_writes_stick = True  # False: tags stay listed as pending
        self.fail_clip_creates = False
        self.lose_create_response = False
        self.retry_safe = False
        self.error_count = 0  # MomentApiClient.error_count
        self.fail_lookups = 0  # this many session lookups fail (an error)
        self.sync_presses: list[dict] = []
        self.fail_sync_presses = 0  # this many lookups of them fail (an error)

    def add_tag(self, tag_id: str, tagged_at: str = TAG_AT_10_10) -> None:
        self.tags[tag_id] = {
            "id": tag_id,
            "tagged_at": tagged_at,
            "game_session_id": SESSION,
            "video_offset_seconds": None,
        }

    async def get_game_session_by_dir(self, recording_group_dir: str):
        self.calls.append(f"session:{recording_group_dir}")
        if self.fail_lookups > 0:
            self.fail_lookups -= 1
            self.error_count += 1
            return None  # what the client returns on an HTTP error
        return self.sessions.get(recording_group_dir)

    async def get_sync_presses(self, game_session_id: str):
        if self.fail_sync_presses > 0:
            self.fail_sync_presses -= 1
            self.error_count += 1
            return []  # what the client returns on an HTTP error
        return self.sync_presses

    async def update_sync_press(self, anchor_id, **result):
        self.calls.append(f"press:{anchor_id}:{result['status']}")
        return True

    async def get_pending_tags(self, game_session_id: str):
        self.calls.append(f"pending:{game_session_id}")
        return [
            dict(t, retry_safe_clip=self.retry_safe)
            for t in self.tags.values()
            if t["game_session_id"] == game_session_id
            and (
                t["video_offset_seconds"] is None
                or (
                    self.retry_safe
                    and not any(
                        c["moment_tag_id"] == t["id"] and c["status"] != "pending"
                        for c in self.clips
                    )
                )
            )
        ]

    async def update_tag_offset(self, tag_id, video_offset, trimmed_offset=None):
        self.calls.append(f"offset:{tag_id}")
        if self.fail_offset_writes > 0:
            self.fail_offset_writes -= 1
            self.error_count += 1
            return None  # what the client returns on an HTTP error
        if self.offset_writes_stick:
            self.tags[tag_id]["video_offset_seconds"] = video_offset
            self.tags[tag_id]["trimmed_offset_seconds"] = trimmed_offset
        return dict(self.tags[tag_id])

    async def create_clip(self, **fields):
        self.calls.append(f"clip:{fields['moment_tag_id']}")
        if self.fail_clip_creates:
            self.error_count += 1
            return None  # what the client returns on an HTTP error
        if self.retry_safe:
            for clip in self.clips:
                if clip["moment_tag_id"] == fields["moment_tag_id"]:
                    return clip
        clip = {"id": f"clip-{len(self.clips) + 1}", "status": "pending", **fields}
        self.clips.append(clip)
        if self.lose_create_response:
            self.lose_create_response = False
            return None
        return clip

    async def get_pending_highlights(self):
        return []


class FakeClipProcessor:
    def __init__(self) -> None:
        self.tasks: list = []

    async def add_work(self, task, *, confirm_saved=False) -> bool:
        self.tasks.append(task)
        return True


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _stage_group(
    storage: Path,
    status: str | None,
    *,
    name: str = GROUP,
    raw: bool = True,
    broadcast: bool = False,
) -> tuple[Path, Path]:
    """A group dir as the pipeline leaves it: state.json with ``status`` and
    one 90-minute recording, match info with a 5-minute trim start, the
    untrimmed ``combined.mp4`` (never a clip source), the trimmed
    ``<slug>-raw.mp4`` at the exact path the match info names and, with
    ``broadcast``, ``<slug>.mp4`` beside it. Returns ``(raw, broadcast)``."""
    group = storage / name
    group.mkdir(parents=True, exist_ok=True)
    recording = str(group / "10.00.00-11.30.00.mp4")
    state: dict = {
        "files": {
            recording: {
                "file_path": recording,
                "start_time": "2026-07-01T10:00:00",
                "end_time": "2026-07-01T11:30:00",
                "status": "trimmed",
            }
        }
    }
    if status is not None:
        state["status"] = status
    (group / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (group / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Flash\nopponent_team_name = IYSA\n"
        "location = home\nstart_time_offset = 00:05:00\n",
        encoding="utf-8",
    )
    (group / "combined.mp4").write_bytes(b"\x00" * 16)
    info = MatchInfo.from_file(str(group / "match_info.ini"))
    raw_path = Path(
        get_trimmed_video_path(str(group), info, str(storage), create_dir=False)
    )
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw:
        raw_path.write_bytes(b"\x00" * 16)
    broadcast_path = raw_path.with_name(raw_path.name[: -len("-raw.mp4")] + ".mp4")
    if broadcast:
        broadcast_path.write_bytes(b"\x00" * 16)  # written after the raw: current
    return raw_path, broadcast_path


def _set_status(storage: Path, status: str, name: str = GROUP) -> None:
    """Change the group's status the way the pipeline does: rewrite state.json
    (its mtime moves, which is what makes the processor look again)."""
    state_file = storage / name / "state.json"
    before = os.stat(state_file).st_mtime
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state["status"] = status
    state_file.write_text(json.dumps(state), encoding="utf-8")
    os.utime(state_file, (before + 5, before + 5))


def _processor(
    storage: Path,
    api: FakeMomentApi,
    *,
    render_expected: bool = False,
    after_upload: str = "keep",
    changes: RemoteChanges | None = None,
):
    config = MagicMock()
    config.app.timezone = "America/New_York"
    config.archive.after_upload = after_upload
    config.post_trim_processing_active.return_value = render_expected
    clips = FakeClipProcessor()
    processor = ClipDiscoveryProcessor(
        storage_path=str(storage),
        config=config,
        api_client=api,
        clip_processor=clips,
        changes=changes,
    )
    clock = FakeClock()
    processor._clock = clock
    return processor, clips, clock


def _api_with_tag() -> FakeMomentApi:
    api = FakeMomentApi()
    api.add_tag("tag-00000001")
    return api


@pytest.mark.asyncio
async def test_late_clip_uses_the_published_timeline_and_ends_with_the_video(tmp_path):
    raw, _ = _stage_group(tmp_path, "complete")
    group = tmp_path / GROUP
    state_path = group / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    recordings = {}
    for start, level in ((0, 35), (20, 170)):
        path = group / f"camera-{start}.mp4"
        with av.open(str(path), "w") as output:
            stream = output.add_stream(
                "libx264",
                rate=Fraction(30000, 1001),
                options={"g": "60", "sc_threshold": "0", "bf": "2"},
            )
            stream.width = stream.height = 64
            stream.pix_fmt = "yuv420p"
            for _ in range(301):
                frame = av.VideoFrame(64, 64, "yuv420p")
                for plane in frame.planes:
                    plane.update(bytes([level]) * plane.buffer_size)
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        recordings[str(path)] = {
            "file_path": str(path),
            "start_time": f"2026-07-01T10:00:{start:02}",
            "end_time": f"2026-07-01T10:00:{start + 10:02}",
            "status": "trimmed",
        }
    state["files"] = recordings
    state_path.write_text(json.dumps(state), encoding="utf-8")
    match_path = group / "match_info.ini"
    match_path.write_text(
        match_path.read_text(encoding="utf-8").replace("00:05:00", "00:00:03"),
        encoding="utf-8",
    )
    combined = str(group / "combined.mp4")
    assert await combine_videos(list(recordings), combined)
    assert await trim_video(combined, str(raw), "00:00:03")

    api = _api_with_tag()
    tag = api.tags["tag-00000001"]
    tag["tagged_at"] = "2026-07-01T14:00:24+00:00"
    tag["recording_tagged_at"] = "2026-07-01T14:00:28+00:00"
    api.add_tag("gap", "2026-07-01T14:00:13+00:00")
    processor, clips, _ = _processor(tmp_path, api)
    await processor.discover_work()

    [task] = clips.tasks
    files = recording_files_of(state)
    spans = playback_spans(camera_spans(str(raw), files), "America/New_York")
    match = match_playback_span(datetime(2026, 7, 1, 14, 0, 28, tzinfo=UTC), spans)
    assert match is not None
    _, expected = match
    assert api.tags["gap"]["video_offset_seconds"] is None
    assert tag["trimmed_offset_seconds"] == pytest.approx(expected)
    with av.open(str(raw)) as source:
        stream = source.streams.video[0]
        origin = float(stream.start_time * stream.time_base)
        assert origin > 0  # Reordered frames exercise the presentation origin.
        assert task.clip_start + 15 == pytest.approx(expected - origin)
        assert task.clip_end == pytest.approx(float(stream.duration * stream.time_base))
    assert await task.execute()
    with av.open(task.clip_output_path) as output:
        frames = list(output.decode(video=0))
        assert bytes(frames[-1].planes[0])[0] > 100  # The second recording's scene.


@pytest.mark.asyncio
async def test_trimmed_timeline_can_disambiguate_an_overlap_in_the_combined_video(
    tmp_path,
):
    raw, _ = _stage_group(tmp_path, "complete")
    group = tmp_path / GROUP
    state_path = group / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    files = {}
    for name in ("early.mp4", "later.mp4"):
        path = str(group / name)
        files[path] = {
            "file_path": path,
            "start_time": "2026-07-01T10:00:00",
            "end_time": "2026-07-01T10:00:10",
            "status": "trimmed",
        }
    state["files"] = files
    state_path.write_text(json.dumps(state), encoding="utf-8")
    first = {
        "file_name": "early.mp4",
        "source_offset": 0.0,
        "video_start": 0.0,
        "duration": 10.0,
    }
    second = {**first, "file_name": "later.mp4", "video_start": 10.0}
    combined = group / "combined.mp4"
    combined.touch()
    save_media_spans(str(combined), [first, second])
    save_media_spans(str(raw), [{**second, "video_start": 0.0}])

    api = FakeMomentApi()
    api.add_tag("known-source", "2026-07-01T14:00:03+00:00")
    processor, clips, _ = _processor(tmp_path, api)
    await processor.discover_work()

    assert len(clips.tasks) == 1
    assert api.tags["known-source"]["video_offset_seconds"] == 13.0
    assert api.tags["known-source"]["trimmed_offset_seconds"] == 3.0


# ---------------------------------------------------------------------------
# Status by status: is the recording ready, and which file is the source
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        None,
        "pending",
        "downloaded",
        "combined",
        "combine_failed",
        "trim_failed",
        "not_a_game",
        "skipped",
        "uploaded",  # the old code waited for this; nothing ever sets it
    ],
)
async def test_a_recording_with_no_settled_trimmed_video_is_left_alone(
    tmp_path, status
):
    # Even with a trimmed file on disk (left from before a re-trim): the
    # status says the timeline is not settled, so nothing is asked or cut.
    _stage_group(tmp_path, status)
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    assert api.calls == []
    assert clips.tasks == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        "trimmed",  # no post-trim processing: the trimmed video is final
        "pipeline_queued_reprocess",
        "ball_tracking_complete",  # default install, waiting to upload
        "pipeline_complete",  # a pipeline that rendered no broadcast
        "pipeline_failed",
        "pipeline_cancelled",
        "complete",  # default install, uploaded: its final status
        "archived",  # left by an earlier [ARCHIVE] setting; nothing archives now
    ],
)
async def test_without_a_broadcast_the_trimmed_full_field_video_is_cut(
    tmp_path, status
):
    raw, _ = _stage_group(tmp_path, status)
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, render_expected=False)

    await processor.discover_work()

    assert [t.trimmed_video_path for t in clips.tasks] == [str(raw)]
    task = clips.tasks[0]
    # 10:10 is 300 s into the trimmed video; 15 s either side.
    assert (task.clip_start, task.clip_end) == (285.0, 315.0)
    assert task.tag_id == "tag-00000001"
    assert task.clip_id == api.clips[0]["id"]
    assert task.clip_output_path == os.path.join(
        str(tmp_path / GROUP), "clips", "clip_tag-0000_285s.mp4"
    )
    assert api.tags["tag-00000001"]["video_offset_seconds"] == 600.0
    assert api.tags["tag-00000001"]["trimmed_offset_seconds"] == 300.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    # upload_blocked: YouTube refused the upload; the local videos are still cut
    # from (codex review round 18 -- main left such a group pipeline_complete).
    [
        "ball_tracking_complete",
        "pipeline_complete",
        "complete",
        "archived",
        "upload_blocked",
    ],
)
async def test_a_finished_broadcast_is_the_source(tmp_path, status):
    _, broadcast = _stage_group(tmp_path, status, broadcast=True)
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, render_expected=True)

    await processor.discover_work()

    assert [t.trimmed_video_path for t in clips.tasks] == [str(broadcast)]
    assert (clips.tasks[0].clip_start, clips.tasks[0].clip_end) == (285.0, 315.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["pipeline_failed", "pipeline_cancelled"])
async def test_a_broadcast_left_by_a_failed_render_is_not_used(tmp_path, status):
    # The render writes <slug>.mp4 in place; after a failure or a cancel the
    # file on disk may be partial. The trimmed full-field video is cut.
    raw, _ = _stage_group(tmp_path, status, broadcast=True)
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, render_expected=True)

    await processor.discover_work()

    assert [t.trimmed_video_path for t in clips.tasks] == [str(raw)]


@pytest.mark.asyncio
async def test_a_broadcast_older_than_the_trim_is_not_used(tmp_path):
    raw, broadcast = _stage_group(tmp_path, "complete", broadcast=True)
    st = os.stat(raw)
    os.utime(broadcast, (st.st_atime, st.st_mtime - 60))
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    assert [t.trimmed_video_path for t in clips.tasks] == [str(raw)]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["trimmed", "pipeline_queued_reprocess"])
async def test_tags_wait_for_a_render_that_is_still_to_come(tmp_path, status):
    """With a broadcast render on this install, a trimmed game's tags are not
    cut from the full-field file (they would never be revisited): they wait,
    and are cut from the broadcast when the render finishes."""
    _, broadcast = _stage_group(tmp_path, status)
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, render_expected=True)

    await processor.discover_work()
    await processor.discover_work()

    assert api.calls == []  # nothing asked, so the tag is still pending
    assert clips.tasks == []

    broadcast.write_bytes(b"\x00" * 16)  # the render lands ...
    _set_status(tmp_path, "pipeline_complete")  # ... and the status says so
    await processor.discover_work()

    assert [t.trimmed_video_path for t in clips.tasks] == [str(broadcast)]


@pytest.mark.asyncio
async def test_a_render_still_writing_its_file_is_not_cut_from(tmp_path):
    # Mid-render: <slug>.mp4 exists and grows, the status is still trimmed.
    _stage_group(tmp_path, "trimmed", broadcast=True)
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, render_expected=True)

    await processor.discover_work()

    assert clips.tasks == []


@pytest.mark.asyncio
@pytest.mark.parametrize("after_upload", ["keep", "copy", "move", "discard"])
async def test_an_archived_game_whose_files_are_gone_is_left_alone(
    tmp_path, after_upload
):
    # Files moved off this drive (a reclaim, now or under an earlier setting).
    _stage_group(tmp_path, "archived", raw=False)
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, after_upload=after_upload)

    await processor.discover_work()

    assert api.calls == []
    assert clips.tasks == []
    # The lookup is read only: nothing recreated in the archived group.
    assert not any(p.name.endswith("-raw.mp4") for p in (tmp_path / GROUP).rglob("*"))


@pytest.mark.asyncio
async def test_copy_archive_cuts_once_the_copy_is_done(tmp_path):
    """[ARCHIVE] after_upload = copy: the archive copies the game folder file
    by file after the upload. A clip written into ``clips/`` during that copy
    could be copied half-written, so a ``complete`` game waits; once it is
    ``archived`` the local files stay and its tags are cut."""
    raw, _ = _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, after_upload="copy")

    await processor.discover_work()
    assert api.calls == []
    assert clips.tasks == []

    _set_status(tmp_path, "archived")
    await processor.discover_work()

    assert [t.trimmed_video_path for t in clips.tasks] == [str(raw)]


@pytest.mark.asyncio
@pytest.mark.parametrize("after_upload", ["move", "discard"])
@pytest.mark.parametrize("status", ["complete", "archived"])
async def test_a_game_leaving_this_drive_is_never_cut(tmp_path, after_upload, status):
    """[ARCHIVE] after_upload = move / discard: a ``complete`` game is about to
    have its files removed and an ``archived`` one with files still present is
    part way through removal. The removal deletes exactly the files it listed,
    so a clip written now would be left in the folder or cut from a file being
    deleted. Nothing is asked and nothing is written."""
    _stage_group(tmp_path, status)
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, after_upload=after_upload)
    before = sorted(p.name for p in (tmp_path / GROUP).rglob("*"))

    await processor.discover_work()

    assert api.calls == []
    assert clips.tasks == []
    assert sorted(p.name for p in (tmp_path / GROUP).rglob("*")) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("after_upload", ["copy", "move", "discard"])
async def test_the_archive_setting_does_not_hold_a_game_before_upload(
    tmp_path, after_upload
):
    # Archiving starts only after the upload, so a game still waiting to
    # upload is cut whatever the setting.
    raw, _ = _stage_group(tmp_path, "ball_tracking_complete")
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api, after_upload=after_upload)

    await processor.discover_work()

    assert [t.trimmed_video_path for t in clips.tasks] == [str(raw)]


@pytest.mark.asyncio
async def test_combined_mp4_is_never_the_source(tmp_path):
    _stage_group(tmp_path, "complete", raw=False)  # only combined.mp4 is left
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    assert (tmp_path / GROUP / "combined.mp4").is_file()
    assert clips.tasks == []
    assert api.tags["tag-00000001"]["video_offset_seconds"] is None


@pytest.mark.asyncio
async def test_a_recording_with_no_game_session_is_skipped(tmp_path):
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.sessions.clear()
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    assert api.calls == [f"session:{GROUP}"]
    assert clips.tasks == []


@pytest.mark.asyncio
async def test_directories_that_are_not_recordings_are_ignored(tmp_path):
    (tmp_path / "highlights").mkdir()
    (tmp_path / "loose-file.txt").write_text("x", encoding="utf-8")
    api = _api_with_tag()
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    assert api.calls == []
    assert list((tmp_path / "highlights").iterdir()) == []  # no lock file left


# ---------------------------------------------------------------------------
# A tag that arrives after the game is finished
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tag_that_arrives_after_the_game_is_complete_becomes_a_clip(tmp_path):
    _, broadcast = _stage_group(tmp_path, "complete", broadcast=True)
    api = FakeMomentApi()
    processor, clips, clock = _processor(tmp_path, api)

    await processor.discover_work()  # the game is finished; no tags yet
    assert clips.tasks == []

    api.add_tag("tag-late0001")
    clock.now += processor.settled_recheck_seconds
    await processor.discover_work()

    assert [t.tag_id for t in clips.tasks] == ["tag-late0001"]
    assert clips.tasks[0].trimmed_video_path == str(broadcast)


@pytest.mark.asyncio
async def test_a_finished_game_is_not_asked_about_on_every_poll(tmp_path):
    """Every finished game stays on disk by default; asking about each one on
    each poll would be two requests per game per minute, for good."""
    _stage_group(tmp_path, "complete")
    api = FakeMomentApi()
    processor, _, clock = _processor(tmp_path, api)

    await processor.discover_work()
    first = list(api.calls)
    assert first == [f"session:{GROUP}", f"pending:{SESSION}"]

    clock.now += processor.settled_recheck_seconds - 1
    await processor.discover_work()
    assert api.calls == first

    clock.now += 1
    await processor.discover_work()
    assert api.calls == first * 2


@pytest.mark.asyncio
async def test_with_a_work_counter_a_finished_game_is_asked_about_only_on_a_change(
    tmp_path,
):
    """With the device link's work counter, no timer: a finished game is asked
    about again only once the counter moved (a tag arrived or changed)."""
    _stage_group(tmp_path, "complete")
    api = FakeMomentApi()
    changes = RemoteChanges()
    changes.note(work=4, schedule=1)
    processor, clips, clock = _processor(tmp_path, api, changes=changes)

    await processor.discover_work()
    first = list(api.calls)
    assert first == [f"session:{GROUP}", f"pending:{SESSION}"]

    clock.now += 7 * 24 * 3600  # however long: no change, no request
    await processor.discover_work()
    assert api.calls == first

    api.add_tag("tag-00000001")
    changes.note(work=5, schedule=None)
    await processor.discover_work()
    assert api.calls[: 2 * len(first)] == first * 2
    assert [t.tag_id for t in clips.tasks] == ["tag-00000001"]


@pytest.mark.asyncio
async def test_a_failed_check_is_retried_after_a_growing_wait(tmp_path):
    """An error is not "no tags": the game is asked about again, after a wait
    that doubles, even though the work counter did not move."""
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.fail_lookups = 2
    changes = RemoteChanges()
    changes.note(work=4, schedule=1)
    processor, clips, clock = _processor(tmp_path, api, changes=changes)

    await processor.discover_work()  # fails
    lookups = api.calls.count(f"session:{GROUP}")
    clock.now += processor.retry_seconds - 1
    await processor.discover_work()
    assert api.calls.count(f"session:{GROUP}") == lookups  # still waiting

    clock.now += 1
    await processor.discover_work()  # fails again: the wait doubles
    clock.now += processor.retry_seconds
    await processor.discover_work()
    assert api.calls.count(f"session:{GROUP}") == lookups + 1
    clock.now += processor.retry_seconds
    await processor.discover_work()  # works

    assert [t.tag_id for t in clips.tasks] == ["tag-00000001"]


@pytest.mark.asyncio
async def test_sync_tunes_are_reported_before_the_tags_are_asked_for(
    tmp_path, monkeypatch
):
    """The server times the tags by the tunes, and a tag is cut only once."""
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.sync_presses = [
        {
            "id": "press-1",
            "chirp_pattern": "v2-G6-E7-B6-C7-D7",
            "device_timestamp": "2026-07-01T14:01:00+00:00",
            "status": "pending",
        }
    ]
    module = "video_grouper.task_processors.services.sync_tunes"
    monkeypatch.setattr(f"{module}.camera_spans", lambda *a: ["span"])
    monkeypatch.setattr(f"{module}.playback_spans", lambda *a: ["span"])
    monkeypatch.setattr(f"{module}._listen", lambda *a: [(60.0, 1782914500.0)])
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    assert api.calls.index("press:press-1:detected") < api.calls.index(
        f"pending:{SESSION}"
    )
    assert len(clips.tasks) == 1


@pytest.mark.asyncio
async def test_tags_wait_when_the_sync_presses_cannot_be_asked_for(tmp_path):
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.fail_sync_presses = 1
    processor, clips, clock = _processor(tmp_path, api)

    await processor.discover_work()
    assert clips.tasks == []
    clock.now += processor.retry_seconds
    await processor.discover_work()
    assert len(clips.tasks) == 1


@pytest.mark.asyncio
async def test_a_failure_to_listen_leaves_the_tags_as_they_are(tmp_path):
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.sync_presses = [{"chirp_pattern": "v2-G6-E7-B6-C7-D7"}]  # no time in it
    processor, clips, _ = _processor(tmp_path, api)
    await processor.discover_work()
    assert len(clips.tasks) == 1


@pytest.mark.asyncio
async def test_replacing_footage_rechecks_pending_tags_without_a_state_write(tmp_path):
    raw, _ = _stage_group(tmp_path, "complete")
    api = FakeMomentApi()
    processor, clips, _ = _processor(tmp_path, api)
    await processor.discover_work()

    api.add_tag("tag-00000001")
    raw.write_bytes(b"replacement recording")
    await processor.discover_work()

    assert len(clips.tasks) == 1


@pytest.mark.asyncio
async def test_a_change_to_the_recording_is_checked_at_once(tmp_path):
    _stage_group(tmp_path, "ball_tracking_complete")
    api = FakeMomentApi()
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()
    api.add_tag("tag-00000001")
    _set_status(tmp_path, "complete")  # the upload finished
    await processor.discover_work()  # same clock: no recheck interval passed

    assert [t.tag_id for t in clips.tasks] == ["tag-00000001"]


# ---------------------------------------------------------------------------
# A tag becomes a clip exactly once
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_duplicate_clip_on_the_next_poll(tmp_path):
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    processor, clips, clock = _processor(tmp_path, api)

    await processor.discover_work()
    for _ in range(3):
        clock.now += processor.settled_recheck_seconds
        await processor.discover_work()

    assert [c["moment_tag_id"] for c in api.clips] == ["tag-00000001"]
    assert len(clips.tasks) == 1
    assert api.calls.count("offset:tag-00000001") == 1


@pytest.mark.asyncio
async def test_no_duplicate_when_the_tag_is_handed_back_as_pending(tmp_path):
    # The offset write was accepted but the pending list still has the tag.
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.offset_writes_stick = False
    processor, clips, clock = _processor(tmp_path, api)

    await processor.discover_work()
    clock.now += processor.settled_recheck_seconds
    await processor.discover_work()

    assert len(api.clips) == 1
    assert len(clips.tasks) == 1


@pytest.mark.asyncio
async def test_no_clip_until_the_offset_is_saved_then_exactly_one(tmp_path):
    """The saved offset is what takes a tag off the pending list. A clip
    created without it would be created again on the next poll."""
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.fail_offset_writes = 1
    processor, clips, clock = _processor(tmp_path, api)

    await processor.discover_work()
    assert api.clips == []
    assert clips.tasks == []

    # The very next poll (a minute later): the failed write's retry wait.
    clock.now += processor.retry_seconds
    await processor.discover_work()
    await processor.discover_work()

    assert len(api.clips) == 1
    assert len(clips.tasks) == 1


@pytest.mark.asyncio
async def test_legacy_server_keeps_the_offset_first_protocol(tmp_path):
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.fail_clip_creates = True
    processor, clips, clock = _processor(tmp_path, api)

    await processor.discover_work()
    clock.now += processor.settled_recheck_seconds
    await processor.discover_work()

    assert clips.tasks == []
    assert api.calls.count("clip:tag-00000001") == 1


@pytest.mark.asyncio
async def test_clip_handoff_retries_lost_response_and_disk_failure_across_restart(
    tmp_path,
):
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.retry_safe = True
    api.lose_create_response = True
    processor, _, _ = _processor(tmp_path, api)
    register_service_tasks()
    queue = ClipProcessor(str(tmp_path), processor.config, api)
    processor.clip_processor = queue
    tag = api.tags["tag-00000001"]

    # The server created the record, but the client did not receive it.
    await processor.discover_work()
    [clip] = api.clips
    assert tag["video_offset_seconds"] is None

    # The first queue write fails. A retry must re-save the same in-memory task.
    queue_file = tmp_path / queue.get_state_file_name()
    queue_file.mkdir()
    await processor.discover_work()
    assert tag["video_offset_seconds"] is None
    queue_file.rmdir()
    api.fail_offset_writes = 1
    await processor.discover_work()
    assert tag["video_offset_seconds"] is None
    assert len(json.loads(queue_file.read_text(encoding="utf-8"))["queue"]) == 1
    await queue.stop()

    # The worker restarted before the acknowledgement. Restore the actual queue
    # and prove discovery reuses the same record and local task.
    restarted, _, _ = _processor(tmp_path, api)
    restored_queue = ClipProcessor(str(tmp_path), restarted.config, api)
    restarted.clip_processor = restored_queue
    with patch.object(restored_queue, "_run", new_callable=AsyncMock):
        await restored_queue.start()
        await restarted.discover_work()
        await restored_queue.stop()

    assert api.clips == [clip]
    assert tag["video_offset_seconds"] == 600.0
    [persisted] = json.loads(queue_file.read_text(encoding="utf-8"))["queue"]
    assert persisted["clip_id"] == clip["id"]


@pytest.mark.asyncio
async def test_recovered_clip_cannot_cut_a_stale_range_outside_the_tag(tmp_path):
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.retry_safe = True
    api.clips.append(
        {
            "id": "earlier-cut",
            "moment_tag_id": "tag-00000001",
            "status": "pending",
            "clip_start_offset": 0.0,
            "clip_end_offset": 30.0,
        }
    )
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    assert clips.tasks == []
    assert api.tags["tag-00000001"]["video_offset_seconds"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("tagged_at", [TAG_BEFORE_KICKOFF, TAG_NEXT_DAY])
async def test_a_tag_outside_the_trimmed_video_is_judged_once(tmp_path, tagged_at):
    _stage_group(tmp_path, "complete")
    api = FakeMomentApi()
    api.add_tag("tag-outside1", tagged_at)
    api.add_tag("tag-00000001")
    processor, clips, clock = _processor(tmp_path, api)

    await processor.discover_work()
    clock.now += processor.settled_recheck_seconds
    await processor.discover_work()

    # The tag that fits is cut; the other never gets an offset or a clip.
    assert [t.tag_id for t in clips.tasks] == ["tag-00000001"]
    assert api.tags["tag-outside1"]["video_offset_seconds"] is None
    assert "offset:tag-outside1" not in api.calls


@pytest.mark.asyncio
async def test_one_broken_recording_does_not_stop_the_others(tmp_path):
    _stage_group(tmp_path, "complete", name="2026.06.01-10.00.00")
    raw, _ = _stage_group(tmp_path, "complete")
    api = FakeMomentApi()
    api.sessions["2026.06.01-10.00.00"] = {"id": "gs-broken"}
    api.tags["tag-broken01"] = {
        "id": "tag-broken01",
        "tagged_at": "not a timestamp",
        "game_session_id": "gs-broken",
        "video_offset_seconds": None,
    }
    api.add_tag("tag-00000001")
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    assert [t.tag_id for t in clips.tasks] == ["tag-00000001"]
    assert clips.tasks[0].trimmed_video_path == str(raw)


@pytest.mark.asyncio
async def test_a_clip_keeps_the_upload_privacy_the_server_asked_for(tmp_path):
    _stage_group(tmp_path, "complete", broadcast=True)
    api = FakeMomentApi()
    api.add_tag("tag-unlisted")
    api.tags["tag-unlisted"]["upload_privacy"] = "unlisted"
    api.add_tag("tag-default1")
    api.add_tag("tag-unknown1")
    api.tags["tag-unknown1"]["upload_privacy"] = "everyone"
    processor, clips, _ = _processor(tmp_path, api)

    await processor.discover_work()

    privacy = {t.tag_id: t.privacy_status for t in clips.tasks}
    assert privacy == {
        "tag-unlisted": "unlisted",
        "tag-default1": None,  # the configured [YOUTUBE] privacy_status applies
        "tag-unknown1": None,  # an unknown value is never sent to YouTube
    }


@pytest.mark.parametrize(
    "value", [[], {}, ["unlisted"], 1, True, "Unlisted", " unlisted", "secret", None]
)
def test_an_unexpected_upload_privacy_falls_back_to_the_config(value):
    from video_grouper.task_processors.clip_discovery_processor import requested_privacy

    assert requested_privacy({"upload_privacy": value}) is None


@pytest.mark.parametrize("value", ["private", "unlisted", "public"])
def test_an_allowed_upload_privacy_is_kept(value):
    from video_grouper.task_processors.clip_discovery_processor import requested_privacy

    assert requested_privacy({"upload_privacy": value}) == value


@pytest.mark.asyncio
async def test_a_clip_record_that_keeps_failing_is_retried_after_a_growing_wait(
    tmp_path,
):
    """The tags are listed but the clip record can't be saved (TTT answers
    503): the work counter won't move for that, so the game is asked about
    again after a doubling wait, not on every poll."""
    _stage_group(tmp_path, "complete")
    api = _api_with_tag()
    api.retry_safe = True
    api.fail_clip_creates = True
    changes = RemoteChanges()
    changes.note(work=4, schedule=1)
    processor, clips, clock = _processor(tmp_path, api, changes=changes)

    for _ in range(30):  # half an hour of once-a-minute polls
        await processor.discover_work()
        clock.now += 60
    # 0, 1, 3, 7, 15 and 25 minutes (waits of 1, 2, 4, 8, then 10 minutes)
    assert api.calls.count("clip:tag-00000001") == 6

    api.fail_clip_creates = False
    clock.now += processor.retry_max_seconds
    await processor.discover_work()
    assert [t.tag_id for t in clips.tasks] == ["tag-00000001"]


def test_retry_waits_survive_a_week_of_failures(tmp_path):
    """2 ** n past ~1,024 failures no longer fits a float: the exponent is
    capped, not only the result."""
    processor, _, _ = _processor(tmp_path, FakeMomentApi())
    processor._retry["g"] = (5000, 0.0)
    processor._check_failed("g")
    assert processor._retry["g"][1] == 1000.0 + processor.retry_max_seconds


@pytest.mark.asyncio
async def test_another_account_with_an_equal_work_sum_is_asked_again(tmp_path):
    """The work counter is a per-account sum: another account's equal sum is
    still a change. The same account and sum stays quiet."""
    _stage_group(tmp_path, "complete")
    api = FakeMomentApi()
    changes = RemoteChanges()
    changes.note(work=4, schedule=1, account="a")
    processor, clips, _ = _processor(tmp_path, api, changes=changes)

    await processor.discover_work()
    first = list(api.calls)
    changes.note(work=4, schedule=1, account="a")
    await processor.discover_work()
    assert api.calls == first  # nothing changed: nothing asked

    api.add_tag("tag-00000001")
    changes.note(work=4, schedule=1, account="b")
    await processor.discover_work()
    assert api.calls[: 2 * len(first)] == first * 2
    assert [t.tag_id for t in clips.tasks] == ["tag-00000001"]


class LeasingMomentApi(FakeMomentApi):
    """A server that leases renders and offers a failed clip again, up to
    three attempts in all. Its work counter does not move for that."""

    def __init__(self) -> None:
        super().__init__()
        self.retry_safe = True
        self.attempts = 0

    async def get_pending_tags(self, game_session_id: str):
        self.calls.append(f"pending:{game_session_id}")
        done = {c["moment_tag_id"] for c in self.clips if c["status"] != "pending"}
        return [
            dict(t, retry_safe_clip=True, render_leases=True)
            for t in self.tags.values()
            if t["id"] not in done
        ]

    async def claim_clip(self, clip_id, plan):
        return {"clip_start_offset": plan["start"], "clip_end_offset": plan["end"]}

    async def finish_clip(self, clip_id, attempt_id, status, youtube_video_id):
        [clip] = self.clips
        if status == "failed":
            self.attempts += 1
            status = "pending" if self.attempts < 3 else "failed"
        clip["status"] = status
        return clip


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [1, 99])
async def test_a_clip_offered_again_after_failing_is_cut_again(
    tmp_path, monkeypatch, failures
):
    """No restart and no work-counter change needed: the app knows the clip
    failed here, and looks for it a few minutes later. Once the server stops
    offering it, the game is left alone again."""
    _stage_group(tmp_path, "complete")
    api = LeasingMomentApi()
    api.add_tag("tag-00000001")
    changes = RemoteChanges()
    changes.note(work=4, schedule=1)
    processor, _, clock = _processor(tmp_path, api, changes=changes)
    config = MagicMock()
    config.youtube.privacy_status = "unlisted"
    uploader = MagicMock(upload_video=MagicMock(return_value="yt-1"))
    clips = ClipProcessor(str(tmp_path), config, api, youtube_uploader=uploader)
    processor = ClipDiscoveryProcessor(
        str(tmp_path), processor.config, api, clips, changes=changes
    )
    processor._clock = clock
    cuts = []

    async def cut(self):
        cuts.append(clock.now)
        if len(cuts) <= failures:
            return False
        Path(self.clip_output_path).parent.mkdir(exist_ok=True)
        Path(self.clip_output_path).write_bytes(b"clip")
        return True

    monkeypatch.setattr(
        "video_grouper.task_processors.tasks.clips.clip_extraction_task."
        "ClipExtractionTask.execute",
        cut,
    )

    async def poll_for(hours: float) -> None:
        for _ in range(int(hours * 60)):
            await processor.discover_work()
            while clips.get_queue_size():
                _, _, task = clips._queue.get_nowait()
                clips._items_by_key.clear()
                await clips.process_item(task)
                clips._queued_items.clear()
            clock.now += 60

    await poll_for(3)
    if failures == 1:
        assert [c["status"] for c in api.clips] == ["ready"]
        assert cuts == [1000.0, 1000.0 + processor.unfinished_recheck_seconds]
    else:
        assert [c["status"] for c in api.clips] == ["failed"]
        assert len(cuts) == 3
    settled = list(api.calls)
    await poll_for(24)
    assert api.calls == settled  # nothing changed: nothing asked


@pytest.mark.asyncio
async def test_a_clip_that_never_finishes_is_not_looked_for_for_ever(tmp_path):
    _stage_group(tmp_path, "complete")
    api = LeasingMomentApi()
    api.add_tag("tag-00000001")
    changes = RemoteChanges()
    changes.note(work=4, schedule=1)
    processor, clips, clock = _processor(tmp_path, api, changes=changes)
    for _ in range(48 * 60):
        await processor.discover_work()
        while clips.tasks:  # another program holds the clip, every time
            clips.on_clip_unfinished(clips.tasks.pop())
        clock.now += 60
    asked = api.calls.count(f"pending:{SESSION}")
    assert asked == 1 + processor.max_unfinished_rechecks
