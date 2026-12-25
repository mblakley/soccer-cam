"""Tests for ClipRequestProcessor, against the work-source interface
(FakeWorkSource). The TTT mapping of claim / complete is tested in
tests/integrations/work/test_ttt_work_source.py."""

import asyncio
import json
import os
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_grouper.integrations.work import CLIP, WorkItem
from video_grouper.integrations.work.fake import FakeWorkSource, WorkCall
from video_grouper.models import MatchInfo
from video_grouper.task_processors.clip_request_processor import ClipRequestProcessor
from video_grouper.utils.paths import get_trimmed_video_path

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_config(folder_id: str | None = "folder-abc"):
    """Minimal Config stand-in exposing the ttt attributes the processor reads."""
    ttt = MagicMock()
    ttt.google_drive_folder_id = folder_id
    config = MagicMock()
    config.ttt = ttt
    return config


def _make_processor(
    tmp_path,
    *,
    work=None,
    drive_uploader=None,
    youtube_uploader=None,
    ntfy_service=None,
    folder_id: str | None = "folder-abc",
):
    """A processor reporting to ``work`` (a FakeWorkSource by default)."""
    drive_uploader = drive_uploader or MagicMock()
    processor = ClipRequestProcessor(
        storage_path=str(tmp_path),
        config=_make_config(folder_id=folder_id),
        work=work if work is not None else FakeWorkSource(),
        drive_uploader=drive_uploader,
        ntfy_service=ntfy_service,
        youtube_uploader=youtube_uploader,
    )
    return processor


def _make_request(
    *,
    req_id: str = "req-00000001-aaaa-bbbb-cccc-000000000000",
    delivery_method: str = "external_storage",
    is_compilation: bool = False,
    segments: list | None = None,
    recording_group_dir: str = "game-2026-04-01",
    opponent: str = "IYSA",
    start_time: str = "2026-04-01T10:00:00Z",
    notes: str | None = None,
):
    if segments is None:
        segments = [{"start_time": 100, "end_time": 130, "label": "goal"}]
    return {
        "id": req_id,
        "delivery_method": delivery_method,
        "is_compilation": is_compilation,
        "segments": segments,
        "notes": notes,
        "game_session": {
            "recording_group_dir": recording_group_dir,
            "opponent_name": opponent,
            "start_time": start_time,
        },
    }


def _stage_recording(
    storage_path: Path,
    group_dir: str,
    *,
    raw: bool = True,
    processed: bool = False,
    rendered: bool = True,
) -> tuple[Path, Path]:
    """Stage a recording dir the way the pipeline leaves it: match info, the
    untrimmed ``combined.mp4`` at the top (never a clip source), the trimmed
    full-field ``<slug>-raw.mp4`` at the exact path the match info names and,
    with ``processed``, the broadcast ``<slug>.mp4`` beside it. The group
    status says whether that render has finished. The default is an install
    with no broadcast render. Returns ``(raw_path, broadcast_path)``."""
    target = storage_path / group_dir
    target.mkdir(parents=True, exist_ok=True)
    (target / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Flash\nopponent_team_name = IYSA\n"
        "location = home\nstart_time_offset = 00:05:00\n"
    )
    info = MatchInfo.from_file(str(target / "match_info.ini"))
    raw_path = Path(
        get_trimmed_video_path(str(target), info, str(storage_path), create_dir=False)
    )
    # conftest's autouse fixture mocks os.makedirs; create the game dir here.
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    (target / "combined.mp4").write_bytes(b"\x00" * 16)
    if raw:
        raw_path.write_bytes(b"\x00" * 16)
    broadcast = raw_path.with_name(raw_path.name[: -len("-raw.mp4")] + ".mp4")
    if processed:
        broadcast.write_bytes(b"\x00" * 16)  # written after the raw: current
    if not raw:
        status = "combined"
    elif processed and rendered:
        status = "pipeline_complete"
    elif processed:
        status = "trimmed"  # the render is still writing <slug>.mp4
    else:
        status = "complete"  # no broadcast render: uploaded as trimmed
    (target / "state.json").write_text(json.dumps({"status": status, "files": {}}))
    return raw_path, broadcast


# ---------------------------------------------------------------------------
# _resolve_recording_dir
# ---------------------------------------------------------------------------


class TestResolveRecordingDir:
    def test_absolute_path_exists(self, tmp_path):
        game_dir = tmp_path / "game-x"
        game_dir.mkdir()
        proc = _make_processor(tmp_path)
        req = {"id": "r1", "game_session": {"recording_group_dir": str(game_dir)}}
        assert proc._resolve_recording_dir(req) == str(game_dir)

    def test_relative_to_storage(self, tmp_path):
        game_dir = tmp_path / "game-x"
        game_dir.mkdir()
        proc = _make_processor(tmp_path)
        req = {"id": "r1", "game_session": {"recording_group_dir": "game-x"}}
        assert proc._resolve_recording_dir(req) == str(game_dir)

    def test_not_found_returns_none(self, tmp_path):
        proc = _make_processor(tmp_path)
        req = {"id": "r1", "game_session": {"recording_group_dir": "missing"}}
        assert proc._resolve_recording_dir(req) is None

    def test_no_recording_group_dir(self, tmp_path):
        proc = _make_processor(tmp_path)
        assert proc._resolve_recording_dir({"id": "r1", "game_session": {}}) is None


# ---------------------------------------------------------------------------
# _find_source_video
# ---------------------------------------------------------------------------


class TestFindSourceVideo:
    """Segment offsets are on the trimmed game-clock timeline, so the source
    is the finished broadcast, else the trimmed full-field video, and never
    the untrimmed combined.mp4 (same rule as reels, #150)."""

    def test_no_broadcast_render_uses_the_trimmed_full_field_video(self, tmp_path):
        # The default install (pipeline off): <slug>-raw.mp4 is the game video.
        raw, _ = _stage_recording(tmp_path, "g")
        proc = _make_processor(tmp_path)
        assert proc._find_source_video(str(tmp_path / "g")) == str(raw)

    def test_finished_broadcast_is_preferred(self, tmp_path):
        _, broadcast = _stage_recording(tmp_path, "g", processed=True)
        proc = _make_processor(tmp_path)
        assert proc._find_source_video(str(tmp_path / "g")) == str(broadcast)

    def test_a_broadcast_still_rendering_is_not_used(self, tmp_path):
        # The render writes <slug>.mp4 in place for the whole render.
        raw, _ = _stage_recording(tmp_path, "g", processed=True, rendered=False)
        proc = _make_processor(tmp_path)
        assert proc._find_source_video(str(tmp_path / "g")) == str(raw)

    def test_a_broadcast_older_than_the_trim_is_not_used(self, tmp_path):
        # After a re-trim the old broadcast is on the old timeline.
        raw, broadcast = _stage_recording(tmp_path, "g", processed=True)
        st = os.stat(raw)
        os.utime(broadcast, (st.st_atime, st.st_mtime - 60))
        proc = _make_processor(tmp_path)
        assert proc._find_source_video(str(tmp_path / "g")) == str(raw)

    def test_combined_mp4_alone_is_never_used(self, tmp_path):
        # Untrimmed: every clip would start early by the pre-game footage.
        _stage_recording(tmp_path, "g", raw=False)
        assert (tmp_path / "g" / "combined.mp4").is_file()
        proc = _make_processor(tmp_path)
        assert proc._find_source_video(str(tmp_path / "g")) is None

    def test_combined_mp4_without_match_info_is_never_used(self, tmp_path):
        # Combined, still waiting for match info: nothing is trimmed yet.
        game_dir = tmp_path / "g"
        game_dir.mkdir()
        (game_dir / "combined.mp4").write_bytes(b"\x00")
        proc = _make_processor(tmp_path)
        assert proc._find_source_video(str(game_dir)) is None

    def test_a_leftover_game_subdir_is_never_picked(self, tmp_path):
        # A team/opponent fix re-trims into a new subdir; the old one stays.
        raw, _ = _stage_recording(tmp_path, "g")
        stale = tmp_path / "g" / "aaa - Flash vs Wrong (home)"
        stale.mkdir()
        (stale / "flash-wrong-home-raw.mp4").write_bytes(b"\x00")
        (stale / "flash-wrong-home.mp4").write_bytes(b"\x00")
        proc = _make_processor(tmp_path)
        assert proc._find_source_video(str(tmp_path / "g")) == str(raw)

    def test_empty_dir(self, tmp_path):
        game_dir = tmp_path / "g"
        game_dir.mkdir()
        proc = _make_processor(tmp_path)
        assert proc._find_source_video(str(game_dir)) is None


# ---------------------------------------------------------------------------
# _extract_segments
# ---------------------------------------------------------------------------


class TestExtractSegments:
    @pytest.mark.asyncio
    async def test_happy_path(self, tmp_path):
        proc = _make_processor(tmp_path)
        segments = [
            {"start_time": 0, "end_time": 10, "label": "a", "sort_order": 0},
            {"start_time": 50, "end_time": 80, "label": "b", "sort_order": 1},
        ]
        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ) as mock_extract:
            paths = await proc._extract_segments(
                "/src/game-raw.mp4", segments, "req12345"
            )
        assert len(paths) == 2
        assert mock_extract.await_count == 2

    @pytest.mark.asyncio
    async def test_invalid_times_skipped(self, tmp_path):
        proc = _make_processor(tmp_path)
        segments = [
            {"start_time": 10, "end_time": 5},  # end <= start
            {"start_time": 0, "end_time": 0},  # zero duration
            {"start_time": 5, "end_time": 15, "label": "good"},
        ]
        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ) as mock_extract:
            paths = await proc._extract_segments(
                "/src/game-raw.mp4", segments, "req12345"
            )
        assert len(paths) == 1
        assert mock_extract.await_count == 1

    @pytest.mark.asyncio
    async def test_extract_failure_continues(self, tmp_path):
        proc = _make_processor(tmp_path)
        segments = [
            {"start_time": 0, "end_time": 10, "label": "a"},
            {"start_time": 20, "end_time": 30, "label": "b"},
        ]
        results = [RuntimeError("boom"), "ok"]

        async def fake_extract(*args, **kwargs):
            r = results.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        with patch("video_grouper.utils.ffmpeg_utils.extract_clip", new=fake_extract):
            paths = await proc._extract_segments(
                "/src/game-raw.mp4", segments, "req12345"
            )
        assert len(paths) == 1

    @pytest.mark.asyncio
    async def test_sort_order_respected(self, tmp_path):
        proc = _make_processor(tmp_path)
        segments = [
            {"start_time": 50, "end_time": 60, "label": "second", "sort_order": 1},
            {"start_time": 0, "end_time": 10, "label": "first", "sort_order": 0},
        ]
        call_order = []

        async def fake_extract(src, start, end, out):
            call_order.append(start)
            return out

        with patch("video_grouper.utils.ffmpeg_utils.extract_clip", new=fake_extract):
            await proc._extract_segments("/src/game-raw.mp4", segments, "req12345")
        assert call_order == [0, 50]


# ---------------------------------------------------------------------------
# _process_request
# ---------------------------------------------------------------------------


class TestProcessRequestDispatch:
    @pytest.mark.asyncio
    async def test_registered_request_uses_the_verified_archive_over_a_same_named_group(
        self, tmp_path
    ):
        group = "2026.04.01-10.00.00"
        storage = tmp_path / "storage"
        archive = tmp_path / "archive"
        archive.mkdir()
        raw, _ = _stage_recording(storage, group)
        source = {
            "recording_group_dir": group,
            "recording_id": "original-capture",
            "team_id": "team",
            "camera_id": "camera",
        }
        scope = {
            "endpoint": "https://api.example.test",
            "team_id": "team",
            "camera_id": "camera",
        }
        original = storage / group
        (original / "state.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "ttt_recording_id": "original-capture",
                    "ttt_recording_scope": scope,
                }
            )
        )
        retained = archive / "2026.04.01 - vs IYSA (home)"
        exact_path = retained / raw.relative_to(original)
        original.rename(retained)
        (retained / ".soccer-cam-archive.json").write_text(
            json.dumps({"source_group": group, "ttt_recording_id": "original-capture"})
        )
        _stage_recording(storage, group)
        (storage / group / "state.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "ttt_recording_id": "different-capture",
                    "ttt_recording_scope": scope,
                }
            )
        )
        work = FakeWorkSource()
        proc = _make_processor(storage, work=work)
        proc.config.archive.path = str(archive)
        proc.config.teams = {}
        proc.config.ttt.api_base_url = scope["endpoint"]
        proc.drive_uploader.upload_and_share.return_value = (
            "https://drive.example/view/1"
        )
        req = _make_request(recording_group_dir=group)
        req["recording_source"] = source
        with patch.object(
            proc, "_extract_segments", new=AsyncMock(return_value=["fixture.mp4"])
        ) as cut:
            await proc._process_request(req)
        assert cut.await_args.args[0] == str(exact_path)
        assert [call.verb for call in work.calls] == ["claim", "complete"]

    @pytest.mark.parametrize("group", ["2026.04.01-10.00.00", "../unrelated"])
    @pytest.mark.asyncio
    async def test_registered_request_holds_without_exact_local_identity(
        self, tmp_path, group
    ):
        (tmp_path / "storage").mkdir()
        work = FakeWorkSource()
        proc = _make_processor(tmp_path / "storage", work=work)
        proc.config.archive.path = ""
        proc.config.teams = {}
        proc.config.ttt.api_base_url = "https://api.example.test"
        _stage_recording(tmp_path / "storage", group)
        req = _make_request(recording_group_dir=group)
        req["recording_source"] = {
            "recording_group_dir": group,
            "recording_id": "id",
            "team_id": "team",
            "camera_id": "camera",
        }
        await proc._process_request(req)
        assert work.calls == []

    @pytest.mark.asyncio
    async def test_registered_request_stops_when_the_claim_names_another_source(
        self, tmp_path
    ):
        group = "2026.04.01-10.00.00"
        storage = tmp_path / "storage"
        _stage_recording(storage, group)
        scope = {
            "endpoint": "https://api.example.test",
            "team_id": "team",
            "camera_id": "camera",
        }
        (storage / group / "state.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "ttt_recording_id": "capture",
                    "ttt_recording_scope": scope,
                }
            )
        )
        source = {
            "recording_group_dir": group,
            "recording_id": "capture",
            "team_id": "team",
            "camera_id": "camera",
        }
        req = _make_request(recording_group_dir=group)
        req["recording_source"] = source
        changed = {**req, "recording_source": {**source, "recording_id": "other"}}
        work = FakeWorkSource(claims={req["id"]: changed})
        proc = _make_processor(storage, work=work)
        proc.config.archive.path = ""
        proc.config.teams = {}
        proc.config.ttt.api_base_url = scope["endpoint"]
        with patch.object(proc, "_extract_segments", new=AsyncMock()) as cut:
            await proc._process_request(req)
        cut.assert_not_awaited()
        # The claim is handed back, not held: the request goes to manual fulfilment.
        assert [call.verb for call in work.calls] == ["claim", "blocked"]

    def _registered(self, tmp_path):
        """A verified live capture and its request; returns (processor parts)."""
        group = "2026.04.01-10.00.00"
        storage = tmp_path / "storage"
        _stage_recording(storage, group)
        scope = {
            "endpoint": "https://api.example.test",
            "team_id": "team",
            "camera_id": "camera",
        }
        (storage / group / "state.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "ttt_recording_id": "capture",
                    "ttt_recording_scope": scope,
                }
            )
        )
        req = _make_request(recording_group_dir=group)
        req["recording_source"] = {
            "recording_group_dir": group,
            "recording_id": "capture",
            "team_id": "team",
            "camera_id": "camera",
        }
        return storage, group, scope, req

    def _processor(self, storage, scope, work):
        proc = _make_processor(storage, work=work)
        proc.config.archive.path = ""
        proc.config.teams = {}
        proc.config.ttt.api_base_url = scope["endpoint"]
        return proc

    @pytest.mark.asyncio
    async def test_registered_request_is_released_when_footage_goes_during_the_claim(
        self, tmp_path
    ):
        storage, group, scope, req = self._registered(tmp_path)

        class ReclaimDuringClaim(FakeWorkSource):
            async def claim(self, item):
                claimed = await super().claim(item)
                (storage / group / "state.json").unlink()  # archive reclaim
                return claimed

        work = ReclaimDuringClaim()
        proc = self._processor(storage, scope, work)
        with patch.object(proc, "_extract_segments", new=AsyncMock()) as cut:
            await proc._process_request(req)
        cut.assert_not_awaited()
        assert [call.verb for call in work.calls] == ["claim", "blocked"]

    @pytest.mark.asyncio
    async def test_registered_request_is_released_once_when_segments_cannot_be_cut(
        self, tmp_path
    ):
        # A segment past the end of the video fails on every attempt: hand it back once
        # rather than claim and fail on every poll. A single failure (a timeout) is
        # retried: only CUT_ATTEMPTS in a row of the same delivery hand it back.
        storage, _, scope, req = self._registered(tmp_path)
        work = FakeWorkSource()
        proc = self._processor(storage, scope, work)
        with patch.object(proc, "_extract_segments", new=AsyncMock(return_value=[])):
            for _ in range(proc.CUT_ATTEMPTS - 1):
                await proc._process_request(req)
            # Not handed back yet; the requester is told why, once (keeping the claim).
            assert [c.args[1] for c in work.calls if c.verb == "blocked"] == [
                {"retryable": True}
            ]
            await proc._process_request(req)
        assert [c.args[1] for c in work.calls if c.verb == "blocked"] == [
            {"retryable": True},
            None,  # the release
        ]
        assert [c.verb for c in work.calls].count("claim") == proc.CUT_ATTEMPTS

    @pytest.mark.asyncio
    async def test_our_claimed_request_is_released_when_its_footage_is_gone(
        self, tmp_path
    ):
        """Codex review round 11: claimed earlier (in_progress, listed only to the
        claiming machine), the footage since discarded: hand it back, don't hold it."""
        storage, group, scope, req = self._registered(tmp_path)
        work = FakeWorkSource()
        proc = self._processor(storage, scope, work)
        shutil.rmtree(storage / group)
        await proc._process_request(dict(req, status="in_progress"))
        assert [call.verb for call in work.calls] == ["blocked"]
        # A request not yet claimed just waits for its footage.
        work.calls.clear()
        await proc._process_request(dict(req, status="pending"))
        assert work.calls == []

    @pytest.mark.asyncio
    async def test_cut_failures_separated_by_a_good_cut_do_not_add_up(self, tmp_path):
        """Codex review round 12: a cut that works (even if its upload then fails)
        ends the run of failures."""
        storage, _, scope, req = self._registered(tmp_path)
        work = FakeWorkSource()
        proc = self._processor(storage, scope, work)
        req["delivery_method"] = "youtube"
        good = ["a.mp4"] * len(req["segments"])
        cuts = [[], [], good, [], []]
        with (
            patch.object(proc, "_extract_segments", new=AsyncMock(side_effect=cuts)),
            patch.object(proc, "_upload_via_youtube", new=AsyncMock(return_value=None)),
        ):
            for _ in cuts:
                await proc._process_request(req)
        # Never handed back; the failed upload only told the requester why (MUST 2).
        blocked = work.called("blocked")
        assert blocked and all(c.args[1] == {"retryable": True} for c in blocked)

    @pytest.mark.asyncio
    async def test_a_partial_cut_of_a_recording_tells_the_requester_before_release(
        self, tmp_path
    ):
        """Codex holistic review (2026-12-04): a recorded request cut only in part
        kept its claim silently until the release; the requester now sees why."""
        storage, _, scope, req = self._registered(tmp_path)
        work = FakeWorkSource()
        proc = self._processor(storage, scope, work)
        req["delivery_method"] = "youtube"
        partial = ["a.mp4"] * (len(req["segments"]) - 1)
        with patch.object(
            proc, "_extract_segments", new=AsyncMock(return_value=partial)
        ):
            for _ in range(proc.CUT_ATTEMPTS):
                await proc._process_request(req)
        blocked = [c.args for c in work.calls if c.verb == "blocked"]
        assert blocked[0][1] == {"retryable": True}
        assert blocked[0][0].startswith("Soccer-Cam could cut only")
        assert blocked[-1][1] is None  # handed back at the last attempt
        assert len(blocked) == 2  # the same reason is told once

    @pytest.mark.asyncio
    async def test_registered_request_is_released_after_repeated_compile_failures(
        self, tmp_path
    ):
        """Codex review round 9: joining the clips (compile) failing counts too."""
        storage, _, scope, req = self._registered(tmp_path)
        work = FakeWorkSource()
        proc = self._processor(storage, scope, work)
        req["delivery_method"] = "youtube"
        with (
            patch.object(
                proc,
                "_extract_segments",
                new=AsyncMock(return_value=["a.mp4"] * len(req["segments"])),
            ),
            patch.object(
                proc,
                "_upload_via_youtube",
                new=AsyncMock(side_effect=RuntimeError("compile timed out")),
            ),
        ):
            for _ in range(proc.CUT_ATTEMPTS):
                await proc._process_request(req)
        # The first failure tells the requester why with the claim kept (once per
        # reason, MUST 2); the last hands the request back.
        assert [(c.verb, c.args[1]) for c in work.calls if c.verb == "blocked"] == [
            ("blocked", {"retryable": True}),
            ("blocked", None),
        ]
        assert [c.verb for c in work.calls].count("claim") == proc.CUT_ATTEMPTS

    @pytest.mark.asyncio
    async def test_archive_of_another_capture_with_the_same_group_name_is_not_used(
        self, tmp_path
    ):
        # Two installs archived same-named groups into one shared root: the folder whose
        # marker names another recording is never cut for this one.
        storage, group, scope, req = self._registered(tmp_path)
        archive = tmp_path / "archive"
        archive.mkdir()
        other = archive / "2026.04.01 - vs IYSA (home)"
        (storage / group).rename(other)
        (other / ".soccer-cam-archive.json").write_text(
            json.dumps({"source_group": group, "ttt_recording_id": "another-capture"})
        )
        (other / "state.json").write_text(
            json.dumps(
                {
                    "status": "archived",
                    "ttt_recording_id": "capture",
                    "ttt_recording_scope": scope,
                }
            )
        )
        work = FakeWorkSource()
        proc = self._processor(storage, scope, work)
        proc.config.archive.path = str(archive)
        with patch.object(proc, "_extract_segments", new=AsyncMock()) as cut:
            await proc._process_request(req)
        cut.assert_not_awaited()
        assert work.calls == []

    @pytest.mark.asyncio
    async def test_missing_segment_leaves_request_open(self, tmp_path):
        _stage_recording(tmp_path, "game-x")
        work = FakeWorkSource()
        drive = MagicMock()
        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(
            delivery_method="external_storage",
            recording_group_dir="game-x",
            segments=[
                {"start_time": 1, "end_time": 6},
                {"start_time": 9, "end_time": 14},
            ],
        )
        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(side_effect=["extracted", RuntimeError("missing segment")]),
        ):
            await proc._process_request(req)

        assert work.calls == [
            WorkCall("claim", CLIP, req["id"]),
            WorkCall(
                "blocked",
                CLIP,
                req["id"],
                ("Soccer-Cam could cut only 1 of 2 clips from the game video.", None),
            ),
        ]
        drive.upload_and_share.assert_not_called()

    @pytest.mark.asyncio
    async def test_external_storage_single_segment(self, tmp_path):
        """external_storage with one segment uploads once to Drive, fulfills with the URL."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()

        drive = MagicMock()
        drive.upload_and_share = MagicMock(return_value="https://drive.example/view/1")

        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(
            delivery_method="external_storage",
            recording_group_dir="game-x",
            segments=[{"start_time": 0, "end_time": 10, "label": "g1"}],
        )

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            await proc._process_request(req)

        assert work.calls == [
            WorkCall("claim", CLIP, req["id"]),
            WorkCall(
                "complete",
                CLIP,
                req["id"],
                (
                    {
                        "url": "https://drive.example/view/1",
                        "notes": "1 clip(s) extracted and uploaded",
                    },
                ),
            ),
        ]
        drive.upload_and_share.assert_called_once()

    @pytest.mark.asyncio
    async def test_external_storage_compilation(self, tmp_path):
        """external_storage + is_compilation merges multi-segment clips to a single Drive upload."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        drive = MagicMock()
        drive.upload_and_share = MagicMock(
            return_value="https://drive.example/view/comp"
        )

        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(
            delivery_method="external_storage",
            recording_group_dir="game-x",
            is_compilation=True,
            segments=[
                {"start_time": 0, "end_time": 10, "label": "a"},
                {"start_time": 20, "end_time": 30, "label": "b"},
                {"start_time": 40, "end_time": 50, "label": "c"},
            ],
        )

        with (
            patch(
                "video_grouper.utils.ffmpeg_utils.extract_clip",
                new=AsyncMock(return_value="ok"),
            ),
            patch(
                "video_grouper.utils.ffmpeg_utils.compile_clips",
                new=AsyncMock(return_value="compiled"),
            ) as mock_compile,
        ):
            await proc._process_request(req)

        mock_compile.assert_awaited_once()
        # Single upload after compilation
        assert drive.upload_and_share.call_count == 1
        assert len(work.called("complete")) == 1

    @pytest.mark.asyncio
    async def test_external_storage_multi_no_compilation(self, tmp_path):
        """external_storage without is_compilation uploads N files with joined URL."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        drive = MagicMock()
        urls = iter(["u1", "u2"])
        drive.upload_and_share = MagicMock(side_effect=lambda *a, **k: next(urls))

        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(
            delivery_method="external_storage",
            recording_group_dir="game-x",
            is_compilation=False,
            segments=[
                {"start_time": 0, "end_time": 10, "label": "a"},
                {"start_time": 20, "end_time": 30, "label": "b"},
            ],
        )

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            await proc._process_request(req)

        assert drive.upload_and_share.call_count == 2
        fulfilled_url = work.called("complete")[0].args[0]["url"]
        assert fulfilled_url == "u1, u2"

    @pytest.mark.asyncio
    async def test_a_stop_part_way_through_drive_files_reuses_the_shared_ones(
        self, tmp_path
    ):
        """Holistic review F2: the first file was shared, then the process stopped.
        The retry reuses its link and uploads only the second."""
        _stage_recording(tmp_path, "game-x")
        work = FakeWorkSource()

        class _Stop(BaseException):
            pass

        calls = []

        def first_then_stop(path, folder, name):
            calls.append(name)
            if len(calls) == 2:
                raise _Stop()
            return f"url-{len(calls)}"

        drive = MagicMock()
        drive.upload_and_share = MagicMock(side_effect=first_then_stop)
        req = _make_request(
            delivery_method="external_storage",
            recording_group_dir="game-x",
            is_compilation=False,
            segments=[
                {"start_time": 0, "end_time": 10, "label": "a"},
                {"start_time": 20, "end_time": 30, "label": "b"},
            ],
        )
        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            with pytest.raises(_Stop):
                await _make_processor(
                    tmp_path, work=work, drive_uploader=drive
                )._process_request(req)
            drive.upload_and_share = MagicMock(return_value="url-second")
            await _make_processor(
                tmp_path, work=work, drive_uploader=drive
            )._process_request(req)

        assert drive.upload_and_share.call_count == 1
        assert work.called("complete")[0].args[0]["url"] == "url-1, url-second"

    @pytest.mark.asyncio
    async def test_youtube_compilation(self, tmp_path):
        """delivery_method=youtube + multi-segment → compile → single YT upload → youtu.be URL."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        yt = MagicMock()
        yt.upload_video = MagicMock(return_value="abc123")

        proc = _make_processor(tmp_path, work=work, youtube_uploader=yt)
        req = _make_request(
            delivery_method="youtube",
            recording_group_dir="game-x",
            is_compilation=True,
            segments=[
                {"start_time": 0, "end_time": 10, "label": "a"},
                {"start_time": 20, "end_time": 30, "label": "b"},
            ],
        )

        with (
            patch(
                "video_grouper.utils.ffmpeg_utils.extract_clip",
                new=AsyncMock(return_value="ok"),
            ),
            patch(
                "video_grouper.utils.ffmpeg_utils.compile_clips",
                new=AsyncMock(return_value="compiled"),
            ) as mock_compile,
        ):
            await proc._process_request(req)

        mock_compile.assert_awaited_once()
        yt.upload_video.assert_called_once()
        fulfilled_url = work.called("complete")[0].args[0]["url"]
        assert fulfilled_url == "https://youtu.be/abc123"

    @pytest.mark.asyncio
    async def test_youtube_single_segment_skips_compile(self, tmp_path):
        """YouTube with one segment uploads directly without compilation."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        yt = MagicMock()
        yt.upload_video = MagicMock(return_value="xyz999")

        proc = _make_processor(tmp_path, work=work, youtube_uploader=yt)
        req = _make_request(
            delivery_method="youtube",
            recording_group_dir="game-x",
            segments=[{"start_time": 0, "end_time": 10, "label": "g1"}],
        )

        with (
            patch(
                "video_grouper.utils.ffmpeg_utils.extract_clip",
                new=AsyncMock(return_value="ok"),
            ),
            patch(
                "video_grouper.utils.ffmpeg_utils.compile_clips",
                new=AsyncMock(return_value="compiled"),
            ) as mock_compile,
        ):
            await proc._process_request(req)

        mock_compile.assert_not_awaited()
        yt.upload_video.assert_called_once()
        assert work.called("complete")[0].args[0]["url"] == "https://youtu.be/xyz999"

    @pytest.mark.asyncio
    async def test_a_stop_right_after_youtube_accepts_does_not_upload_again(
        self, tmp_path
    ):
        """Holistic review F2: the id is saved as YouTube returns it, so a stop
        during YouTube's processing check reuses the upload on the retry."""
        _stage_recording(tmp_path, "game-x")
        work = FakeWorkSource()
        yt = MagicMock()

        class _Stop(BaseException):
            pass

        def accepted_then_stop(*args, on_video_id=None, **kwargs):
            on_video_id("kept-id")
            raise _Stop()  # the process dies during the processing check

        yt.upload_video = MagicMock(side_effect=accepted_then_stop)
        req = _make_request(
            delivery_method="youtube",
            recording_group_dir="game-x",
            segments=[{"start_time": 0, "end_time": 10, "label": "g1"}],
        )
        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            with pytest.raises(_Stop):
                await _make_processor(
                    tmp_path, work=work, youtube_uploader=yt
                )._process_request(req)
            yt.upload_video.reset_mock()
            await _make_processor(
                tmp_path, work=work, youtube_uploader=yt
            )._process_request(req)

        yt.upload_video.assert_not_called()
        assert work.called("complete")[0].args[0]["url"] == "https://youtu.be/kept-id"

    @pytest.mark.asyncio
    async def test_an_upload_ttt_did_not_record_is_not_uploaded_again(self, tmp_path):
        """Codex review round 5: when fulfilment fails after the upload was accepted,
        the next try reuses the upload instead of cutting and uploading a copy."""
        _stage_recording(tmp_path, "game-x")
        work = FakeWorkSource(errors={"complete": RuntimeError("503")})
        yt = MagicMock()
        yt.upload_video = MagicMock(return_value="xyz999")
        proc = _make_processor(tmp_path, work=work, youtube_uploader=yt)
        req = _make_request(
            delivery_method="youtube",
            recording_group_dir="game-x",
            segments=[{"start_time": 0, "end_time": 10, "label": "g1"}],
        )
        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ) as cut:
            await proc._process_request(req)
            work.errors.clear()
            await proc._process_request(req)
        yt.upload_video.assert_called_once()
        assert cut.await_count == 1
        assert [c.args[0]["url"] for c in work.called("complete")] == [
            "https://youtu.be/xyz999",
            "https://youtu.be/xyz999",
        ]
        assert proc.delivery_ledger._read() == {}

    @pytest.mark.asyncio
    async def test_a_saved_delivery_is_recorded_even_once_the_footage_is_gone(
        self, tmp_path
    ):
        """Codex review round 6: archiving the footage after the upload mustn't strand
        a delivery that only needed TTT to record it."""
        work = FakeWorkSource()
        proc = _make_processor(tmp_path, work=work, youtube_uploader=MagicMock())
        req = _make_request(
            delivery_method="youtube",
            recording_group_dir="game-gone",  # never staged: no footage
            segments=[{"start_time": 0, "end_time": 10, "label": "g1"}],
        )
        proc.delivery_ledger.record(proc._delivery_key(req), "https://youtu.be/kept")
        await proc._process_request(req)
        assert [c.args[0]["url"] for c in work.called("complete")] == [
            "https://youtu.be/kept"
        ]
        assert proc.delivery_ledger._read() == {}

    def test_the_delivery_key_follows_the_recording_the_clips_are_cut_from(
        self, tmp_path
    ):
        proc = _make_processor(tmp_path)
        seg = [{"start_time": 0, "end_time": 10}]
        a = _make_request(recording_group_dir="game-a", segments=seg)
        b = _make_request(recording_group_dir="game-b", segments=seg)
        b["id"] = a["id"]
        assert proc._delivery_key(a) != proc._delivery_key(b)
        c = dict(a, is_compilation=not a.get("is_compilation", False))
        assert proc._delivery_key(a) != proc._delivery_key(c)

    @pytest.mark.asyncio
    async def test_youtube_without_uploader_fails_cleanly(self, tmp_path):
        """delivery_method=youtube but no uploader → no fulfill, no crash."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()

        proc = _make_processor(tmp_path, work=work, youtube_uploader=None)
        req = _make_request(delivery_method="youtube", recording_group_dir="game-x")

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            await proc._process_request(req)

        assert work.called("complete") == []

    @pytest.mark.asyncio
    async def test_segments_are_cut_from_the_trimmed_video(self, tmp_path):
        """With no broadcast render, the cut is from <slug>-raw.mp4 at the
        request's own offsets, not from the untrimmed combined.mp4."""
        raw, _ = _stage_recording(tmp_path, "game-x")
        drive = MagicMock()
        drive.upload_and_share = MagicMock(return_value="https://drive.example/v/1")
        proc = _make_processor(tmp_path, drive_uploader=drive)
        req = _make_request(
            recording_group_dir="game-x",
            segments=[{"start_time": 100, "end_time": 130, "label": "goal"}],
        )

        extract = AsyncMock(return_value="ok")
        with patch("video_grouper.utils.ffmpeg_utils.extract_clip", new=extract):
            await proc._process_request(req)

        source, start, end, _out = extract.await_args.args
        assert source == str(raw)
        assert (start, end) == (100, 130)

    @pytest.mark.asyncio
    async def test_segments_are_cut_from_the_finished_broadcast(self, tmp_path):
        _, broadcast = _stage_recording(tmp_path, "game-x", processed=True)
        drive = MagicMock()
        drive.upload_and_share = MagicMock(return_value="https://drive.example/v/1")
        proc = _make_processor(tmp_path, drive_uploader=drive)
        req = _make_request(recording_group_dir="game-x")

        extract = AsyncMock(return_value="ok")
        with patch("video_grouper.utils.ffmpeg_utils.extract_clip", new=extract):
            await proc._process_request(req)

        assert extract.await_args.args[0] == str(broadcast)

    @pytest.mark.asyncio
    async def test_untrimmed_game_waits_unclaimed_and_says_so_once(self, tmp_path):
        """Only combined.mp4 exists: nothing is cut or claimed, the request
        stays pending, and the wait is reported once however often it is
        polled."""
        _stage_recording(tmp_path, "game-x", raw=False)

        work = FakeWorkSource()
        ntfy = MagicMock()
        ntfy.send_notification = AsyncMock()
        proc = _make_processor(tmp_path, work=work, ntfy_service=ntfy)
        req = _make_request(recording_group_dir="game-x")

        extract = AsyncMock(return_value="ok")
        with patch("video_grouper.utils.ffmpeg_utils.extract_clip", new=extract):
            await proc._process_request(req)
            await proc._process_request(req)  # the next poll
            await asyncio.sleep(0)  # let the background notification run

        extract.assert_not_awaited()
        # Nothing claimed; the requester is told why, once however often it's polled.
        assert [(c.verb, c.args[0]) for c in work.calls] == [
            (
                "blocked",
                "Waiting for the game video: the camera manager's Soccer-Cam cuts "
                "clips once the game has been trimmed.",
            )
        ]
        ntfy.send_notification.assert_called_once()
        title, body = ntfy.send_notification.call_args.args
        assert "waiting" in title.lower()
        assert "trimmed" in body

    @pytest.mark.asyncio
    async def test_a_waiting_request_is_cut_once_the_game_is_trimmed(self, tmp_path):
        raw, _ = _stage_recording(tmp_path, "game-x", raw=False)

        work = FakeWorkSource()
        drive = MagicMock()
        drive.upload_and_share = MagicMock(return_value="https://drive.example/v/1")
        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(recording_group_dir="game-x")

        extract = AsyncMock(return_value="ok")
        with patch("video_grouper.utils.ffmpeg_utils.extract_clip", new=extract):
            await proc._process_request(req)
            assert [c.verb for c in work.calls] == ["blocked"]
            raw.write_bytes(b"\x00" * 16)  # the trim finishes
            await proc._process_request(req)

        assert extract.await_args.args[0] == str(raw)
        assert [c.verb for c in work.calls] == ["blocked", "claim", "complete"]

    @pytest.mark.asyncio
    async def test_claim_error_stops_the_request(self, tmp_path):
        """A claim the work source refuses -> no extraction, no complete."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource(errors={"claim": RuntimeError("500 from server")})
        drive = MagicMock()
        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(recording_group_dir="game-x")

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ) as mock_extract:
            await proc._process_request(req)

        mock_extract.assert_not_awaited()
        drive.upload_and_share.assert_not_called()
        assert work.called("complete") == []

    @pytest.mark.asyncio
    async def test_lost_claim_skips_the_request(self, tmp_path):
        """Another worker has the request -> skip it without extracting."""
        _stage_recording(tmp_path, "game-x")

        req = _make_request(recording_group_dir="game-x")
        work = FakeWorkSource(claims={req["id"]: None})
        proc = _make_processor(tmp_path, work=work)

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ) as mock_extract:
            await proc._process_request(req)

        mock_extract.assert_not_awaited()
        assert work.called("complete") == []

    @pytest.mark.asyncio
    async def test_complete_error_is_logged_not_raised(self, tmp_path):
        """A failed complete report leaves the request for retry; no crash."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource(errors={"complete": RuntimeError("502")})
        ntfy = MagicMock()
        ntfy.send_notification = AsyncMock()
        drive = MagicMock()
        drive.upload_and_share = MagicMock(return_value="https://drive.example/view/1")
        proc = _make_processor(
            tmp_path, work=work, drive_uploader=drive, ntfy_service=ntfy
        )

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            await proc._process_request(_make_request(recording_group_dir="game-x"))

        assert len(work.called("complete")) == 1
        ntfy.send_notification.assert_not_called()  # success not announced

    @pytest.mark.asyncio
    async def test_upload_failure_no_fulfill(self, tmp_path):
        """Drive upload failure → no fulfill, request stays in_progress."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        drive = MagicMock()
        drive.upload_and_share = MagicMock(side_effect=RuntimeError("drive boom"))

        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(recording_group_dir="game-x")

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            await proc._process_request(req)

        assert work.called("complete") == []

    @pytest.mark.asyncio
    async def test_external_storage_with_upload_block_uses_resumable_url(
        self, tmp_path
    ):
        """When TTT embeds an upload.resumable_url, soccer-cam PUTs directly to Google."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        # drive_uploader should NOT be used on this path
        drive = MagicMock()
        drive.upload_and_share = MagicMock()

        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(
            delivery_method="external_storage",
            recording_group_dir="game-x",
            segments=[
                {"start_time": 0, "end_time": 10, "label": "a"},
                {"start_time": 20, "end_time": 30, "label": "b"},
            ],
        )
        req["upload"] = {
            "provider": "google_drive",
            "resumable_url": "https://uploads.google.com/session-abc",
            "filename": "vs IYSA req12345.mp4",
            "mime_type": "video/mp4",
        }

        with (
            patch(
                "video_grouper.utils.ffmpeg_utils.extract_clip",
                new=AsyncMock(return_value="ok"),
            ),
            patch(
                "video_grouper.utils.ffmpeg_utils.compile_clips",
                new=AsyncMock(return_value="compiled"),
            ),
            patch(
                "video_grouper.utils.resumable_upload.upload_to_resumable_url",
                new=AsyncMock(return_value="https://drive.google.com/file/d/abc/view"),
            ) as mock_upload,
        ):
            await proc._process_request(req)

        mock_upload.assert_awaited_once()
        # Legacy Drive SDK path must not be used when resumable URL is present
        drive.upload_and_share.assert_not_called()
        assert len(work.called("complete")) == 1
        assert (
            work.called("complete")[0].args[0]["url"]
            == "https://drive.google.com/file/d/abc/view"
        )

    @pytest.mark.asyncio
    async def test_external_storage_resumable_failure_no_fulfill(self, tmp_path):
        """Resumable upload failure leaves request in_progress (no fulfill call)."""
        from video_grouper.utils.resumable_upload import ResumableUploadError

        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        drive = MagicMock()

        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(
            delivery_method="external_storage", recording_group_dir="game-x"
        )
        req["upload"] = {
            "provider": "google_drive",
            "resumable_url": "https://uploads.google.com/session-x",
            "filename": "x.mp4",
            "mime_type": "video/mp4",
        }

        with (
            patch(
                "video_grouper.utils.ffmpeg_utils.extract_clip",
                new=AsyncMock(return_value="ok"),
            ),
            patch(
                "video_grouper.utils.resumable_upload.upload_to_resumable_url",
                new=AsyncMock(side_effect=ResumableUploadError("403 forbidden")),
            ),
        ):
            await proc._process_request(req)

        assert work.called("complete") == []

    @pytest.mark.asyncio
    async def test_external_storage_credential_error_logs_and_skips(
        self, tmp_path, caplog
    ):
        """When TTT surfaces a credential_error, soccer-cam must log it and skip
        the upload — silently falling through to the camera-manager Drive would
        put the requester's footage in the wrong account."""
        import logging as _logging

        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        drive = MagicMock()  # legacy SDK path must NOT be called

        proc = _make_processor(tmp_path, work=work, drive_uploader=drive)
        req = _make_request(
            delivery_method="external_storage", recording_group_dir="game-x"
        )
        # No upload block, but a credential_error from TTT
        req["upload"] = None
        req["credential_error"] = "Requester has not linked a Google Drive account."

        with (
            patch(
                "video_grouper.utils.ffmpeg_utils.extract_clip",
                new=AsyncMock(return_value="ok"),
            ),
            caplog.at_level(_logging.ERROR),
        ):
            await proc._process_request(req)

        # Must surface the error and must NOT touch the legacy Drive SDK
        assert any(
            "Requester has not linked a Google Drive account" in rec.message
            for rec in caplog.records
        )
        drive.upload_and_share.assert_not_called()
        # Request stays in_progress (no fulfill) so it can be retried after re-link
        assert work.called("complete") == []

    @pytest.mark.asyncio
    async def test_unknown_delivery_method_no_upload(self, tmp_path):
        """Unknown delivery_method → no upload, no fulfill."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        drive = MagicMock()
        yt = MagicMock()

        proc = _make_processor(
            tmp_path, work=work, drive_uploader=drive, youtube_uploader=yt
        )
        req = _make_request(
            delivery_method="s3",  # not supported
            recording_group_dir="game-x",
        )

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            await proc._process_request(req)

        drive.upload_and_share.assert_not_called()
        yt.upload_video.assert_not_called()
        assert work.called("complete") == []

    @pytest.mark.asyncio
    async def test_missing_folder_id_no_upload(self, tmp_path):
        """external_storage with no google_drive_folder_id configured → no upload."""
        _stage_recording(tmp_path, "game-x")

        work = FakeWorkSource()
        drive = MagicMock()

        proc = _make_processor(
            tmp_path, work=work, drive_uploader=drive, folder_id=None
        )
        req = _make_request(recording_group_dir="game-x")

        with patch(
            "video_grouper.utils.ffmpeg_utils.extract_clip",
            new=AsyncMock(return_value="ok"),
        ):
            await proc._process_request(req)

        drive.upload_and_share.assert_not_called()
        assert work.called("complete") == []


# ---------------------------------------------------------------------------
# discover_work dedup
# ---------------------------------------------------------------------------


class TestAddWorkDedup:
    """The ``add_work`` path dedups via the QueueProcessor's
    ``_queued_items`` set keyed by ``get_item_key`` (= ttt_id)."""

    @pytest.mark.asyncio
    async def test_duplicate_ttt_ids_skipped(self, tmp_path):
        from video_grouper.task_processors.tasks.clip.clip_request_task import (
            ClipRequestTask,
        )

        processor = _make_processor(tmp_path)
        await processor.add_work(ClipRequestTask(ttt_id="dup", payload={"id": "dup"}))
        await processor.add_work(ClipRequestTask(ttt_id="dup", payload={"id": "dup"}))
        await processor.add_work(
            ClipRequestTask(ttt_id="other", payload={"id": "other"})
        )
        assert processor._queue.qsize() == 2


# ---------------------------------------------------------------------------
# _youtube_metadata
# ---------------------------------------------------------------------------


class TestYoutubeMetadata:
    def test_single_segment_title_uses_label(self, tmp_path):
        proc = _make_processor(tmp_path)
        req = _make_request(
            delivery_method="youtube",
            segments=[{"start_time": 0, "end_time": 10, "label": "goal"}],
        )
        title, desc = proc._youtube_metadata(req)
        assert "IYSA" in title
        assert "goal" in title
        assert "1 clip(s)" in desc

    def test_multi_segment_title_says_highlights(self, tmp_path):
        proc = _make_processor(tmp_path)
        req = _make_request(
            delivery_method="youtube",
            segments=[
                {"start_time": 0, "end_time": 10, "label": "a"},
                {"start_time": 20, "end_time": 30, "label": "b"},
            ],
        )
        title, _ = proc._youtube_metadata(req)
        assert "highlights" in title.lower()

    @pytest.mark.parametrize(
        ("labels", "game", "title"),
        [
            (["Goal"], {"game_date": "2026-12-08"}, "vs IYSA — Goal (2026-12-08)"),
            (
                ["Goal", "Save"],
                {"start_time": "2026-12-08T10:00:00Z"},
                "vs IYSA — highlights (2026-12-08)",
            ),
            (["Goal (header)"], {}, "vs IYSA — Goal (header)"),
        ],
        ids=["one clip", "several clips", "no date"],
    )
    def test_the_title_keeps_its_last_bracket(self, tmp_path, labels, game, title):
        proc = _make_processor(tmp_path)
        req = {
            "game_session": {"opponent_name": "IYSA", **game},
            "segments": [{"label": label} for label in labels],
        }
        assert proc._youtube_metadata(req)[0] == title

    def test_private_notes_are_excluded_from_youtube_description(self, tmp_path):
        proc = _make_processor(tmp_path)
        req = _make_request(
            delivery_method="youtube",
            notes="Focus on jersey #7",
        )
        _, desc = proc._youtube_metadata(req)
        assert "Focus on jersey #7" not in desc


class TestDeliveryProblemReports:
    """Codex review 2026-12-04."""

    @pytest.mark.asyncio
    async def test_an_exact_recording_request_is_handed_back_when_retrying_cannot_help(
        self, tmp_path
    ):
        work = FakeWorkSource()
        proc = _make_processor(tmp_path, work=work)
        req = _make_request(delivery_method="youtube")
        req["recording_source"] = {"recording_id": "capture"}
        item = WorkItem(CLIP, req["id"], req)

        assert await proc._upload_via_youtube(req, ["clip.mp4"]) is None
        assert proc._upload_error_retryable is False
        await proc._report_problem(
            item, proc._upload_error, retryable=proc._upload_error_retryable
        )
        assert work.calls == [
            WorkCall(
                "blocked",
                CLIP,
                req["id"],
                ("The camera manager's Soccer-Cam isn't connected to YouTube.", None),
            )
        ]
        # A failed upload is retried with the claim held: nothing is handed back,
        # but the requester is told why (once per reason; MUST 2, 2026-12-04).
        for _ in range(2):
            await proc._report_problem(
                item, "The YouTube upload failed", retryable=True
            )
        assert work.calls[1:] == [
            WorkCall(
                "blocked",
                CLIP,
                req["id"],
                ("The YouTube upload failed", {"retryable": True}),
            )
        ]

    @pytest.mark.asyncio
    async def test_a_report_ttt_refused_waits_before_it_is_sent_again(self, tmp_path):
        work = FakeWorkSource(errors={"blocked": RuntimeError("503")})
        proc = _make_processor(tmp_path, work=work)
        req = _make_request()
        item = WorkItem(CLIP, req["id"], req)
        for _ in range(3):  # three polls
            await proc._report_problem(item, "Waiting for the game video")
        assert len(work.called("blocked")) == 1
        proc._report_retry_at[req["id"]] = 0.0  # the wait is over
        await proc._report_problem(item, "Waiting for the game video")
        assert len(work.called("blocked")) == 2

    @pytest.mark.asyncio
    async def test_a_release_ttt_refused_is_retried_alone_after_the_wait(
        self, tmp_path
    ):
        """Codex review round 2: no reclaim and recut on every poll."""
        work = FakeWorkSource(errors={"blocked": RuntimeError("503")})
        proc = _make_processor(tmp_path, work=work)
        req = _make_request(delivery_method="youtube")
        req["recording_source"] = {"recording_id": "capture"}
        item = WorkItem(CLIP, req["id"], req)
        await proc._report_problem(item, "No YouTube", retryable=False)
        assert proc._release_pending[req["id"]][1] == "No YouTube"

        await proc._process_request(req)  # next poll, inside the wait
        assert [c.verb for c in work.calls] == ["blocked"]

        work.errors.clear()
        proc._report_retry_at[req["id"]] = 0.0  # the wait is over
        await proc._process_request(req)
        assert [c.verb for c in work.calls] == ["blocked", "blocked"]
        assert proc._release_pending == {}

    @pytest.mark.asyncio
    async def test_a_pending_release_is_dropped_when_the_recording_changes(
        self, tmp_path
    ):
        """Codex review round 7: the retry must not hand back a different recording."""
        work = FakeWorkSource(errors={"blocked": RuntimeError("503")})
        proc = _make_processor(tmp_path, work=work)
        req = _make_request(delivery_method="youtube")
        req["recording_source"] = {"recording_id": "capture-a"}
        await proc._report_problem(
            WorkItem(CLIP, req["id"], req), "No YouTube", retryable=False
        )
        work.errors.clear()
        moved = dict(req, recording_source={"recording_id": "capture-b"})
        proc._verified_source = AsyncMock(return_value=None)  # b isn't here
        await proc._process_request(moved)
        assert [c.verb for c in work.calls] == ["blocked"]  # only the failed one
        assert proc._release_pending == {}

    @pytest.mark.asyncio
    async def test_a_pending_release_is_dropped_when_the_segments_are_corrected(
        self, tmp_path
    ):
        """Codex review round 9: same recording, corrected segments: not handed back."""
        work = FakeWorkSource(errors={"blocked": RuntimeError("503")})
        proc = _make_processor(tmp_path, work=work)
        req = _make_request(delivery_method="youtube")
        req["recording_source"] = {"recording_id": "capture-a"}
        await proc._report_problem(
            WorkItem(CLIP, req["id"], req), "cannot cut", retryable=False
        )
        work.errors.clear()
        fixed = dict(req, segments=[{"start_time": 0, "end_time": 3}])
        proc._verified_source = AsyncMock(return_value=None)
        await proc._process_request(fixed)
        assert [c.verb for c in work.calls] == ["blocked"]
        assert proc._release_pending == {}

    @pytest.mark.asyncio
    async def test_a_pending_release_is_bound_to_the_claimed_payload(self, tmp_path):
        """Codex review round 10: the claim can differ from the poll; the queued
        release is about what was claimed."""
        work = FakeWorkSource(errors={"blocked": RuntimeError("503")})
        proc = _make_processor(tmp_path, work=work)
        polled = _make_request(delivery_method="youtube")
        polled["recording_source"] = {"recording_id": "capture-a"}
        claimed = dict(polled, segments=[])
        proc._verified_source = AsyncMock(return_value="source.mp4")
        work.claim = AsyncMock(return_value=claimed)
        await proc._process_request(polled)
        item, _ = proc._release_pending[polled["id"]]
        assert item.payload["segments"] == []

    @pytest.mark.asyncio
    async def test_clips_that_cannot_be_joined_are_reported_not_swallowed(
        self, tmp_path
    ):
        _stage_recording(tmp_path, "game-x")
        work = FakeWorkSource()
        proc = _make_processor(tmp_path, work=work, youtube_uploader=MagicMock())
        req = _make_request(
            delivery_method="youtube",
            recording_group_dir="game-x",
            segments=[
                {"start_time": 1, "end_time": 6},
                {"start_time": 9, "end_time": 14},
            ],
        )
        with (
            patch(
                "video_grouper.utils.ffmpeg_utils.extract_clip",
                new=AsyncMock(return_value="ok"),
            ),
            patch(
                "video_grouper.utils.ffmpeg_utils.compile_clips",
                new=AsyncMock(side_effect=RuntimeError("ffmpeg died")),
            ),
        ):
            await proc._process_request(req)
        assert [c.verb for c in work.calls] == ["claim", "blocked"]
        assert work.calls[1].args[0] == (
            "Soccer-Cam could not prepare the clips for delivery."
        )

    @pytest.mark.asyncio
    async def test_a_prepare_failure_hands_an_exact_recording_back_only_if_it_repeats(
        self, tmp_path
    ):
        """Codex review round 3: a full disk can pass; three failures in a row can't."""
        proc = _make_processor(tmp_path, work=FakeWorkSource())
        req = _make_request(delivery_method="youtube")
        req["recording_source"] = {"recording_id": "capture"}
        released = []

        async def release(item, reason):
            released.append(reason)

        proc._release = release
        proc._verified_source = AsyncMock(return_value="source.mp4")
        proc.work.claim = AsyncMock(return_value=req)
        proc._extract_segments = AsyncMock(return_value=["a.mp4"])
        proc._upload_via_youtube = AsyncMock(side_effect=RuntimeError("disk full"))
        for attempt in range(1, proc.CUT_ATTEMPTS + 1):
            await proc._process_request(req)
            assert released == (
                []
                if attempt < proc.CUT_ATTEMPTS
                else ["Soccer-Cam could not prepare the clips for delivery."]
            )

    @pytest.mark.asyncio
    async def test_a_drive_credential_error_keeps_an_exact_recording_request(
        self, tmp_path
    ):
        """Codex review round 4: the requester can relink Drive, so the request isn't
        handed back for manual delivery."""
        proc = _make_processor(tmp_path, work=FakeWorkSource())
        req = _make_request(delivery_method="external_storage")
        req["recording_source"] = {"recording_id": "capture"}
        req["credential_error"] = "Requester has not linked a Google Drive account."
        assert await proc._upload_via_drive(req, ["a.mp4"]) is None
        assert proc._upload_error_retryable is True
