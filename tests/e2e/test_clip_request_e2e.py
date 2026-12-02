"""End-to-end test for the clip-request flow: TTT polling → extract → resumable upload → fulfill.

Runs the clip processor, PyAV extraction and compilation, and the resumable upload
protocol with local footage. The TTT client and Google's upload endpoint are stubbed.

Marked `e2e` so it doesn't run in the regular unit sweep. Use:
    uv run pytest tests/e2e/test_clip_request_e2e.py -m e2e -v
"""

from fractions import Fraction
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import av
import httpx
import pytest

from video_grouper.integrations.work.sources.ttt import TTTWorkSource
from video_grouper.task_processors.clip_request_processor import ClipRequestProcessor
from video_grouper.task_processors.recording_locator import MatchInfo
from video_grouper.task_processors.tasks.clip.clip_request_task import ClipRequestTask
from video_grouper.utils.ffmpeg_utils import extract_clip
from video_grouper.utils.paths import get_trimmed_video_path

pytestmark = [pytest.mark.e2e]


def _make_config():
    ttt = MagicMock()
    ttt.google_drive_folder_id = "legacy-folder-not-used"
    config = MagicMock()
    config.ttt = ttt
    return config


def _build_request(req_id: str, recording_group_dir: str, resumable_url: str) -> dict:
    return {
        "id": req_id,
        "delivery_method": "external_storage",
        "is_compilation": True,
        "notes": "e2e test",
        "segments": [
            {"start_time": 1, "end_time": 6, "label": None, "sort_order": 0},
            {"start_time": 9, "end_time": 14, "label": None, "sort_order": 1},
        ],
        "game_session": {
            "recording_group_dir": recording_group_dir,
            "opponent_name": "E2ETEAM",
            "start_time": "2026-04-01T10:00:00Z",
        },
        "upload": {
            "provider": "google_drive",
            "resumable_url": resumable_url,
            "filename": "vs E2ETEAM highlight.mp4",
            "mime_type": "video/mp4",
        },
    }


class TestClipRequestEndToEnd:
    @pytest.mark.parametrize("has_video_gap", [False, True])
    @pytest.mark.asyncio
    async def test_external_storage_with_resumable_url_full_flow(
        self, tmp_path, has_video_gap
    ):
        """A pending external_storage request with upload block runs end-to-end:
        extract → compile → PUT bytes to resumable URL → fulfill in TTT.
        """
        # The real processor cuts the trimmed local game's timeline.
        game_dir = tmp_path / "game-e2e"
        game_dir.mkdir()
        match_info_file = game_dir / "match_info.ini"
        match_info_file.write_text(
            "[MATCH]\nmy_team_name=Blue\nopponent_team_name=Gold\n"
            "location=home\nstart_time_offset=00:00:00\n",
            encoding="utf-8",
        )
        match_info = MatchInfo.from_file(str(match_info_file))
        source_video = Path(
            get_trimmed_video_path(
                str(game_dir), match_info, str(tmp_path), create_dir=False
            )
        )
        source_video.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(source_video), "w") as container:
            source = container.add_stream("libx264", rate=12)
            source.width, source.height, source.pix_fmt = 96, 64, "yuv420p"
            source.options = {"g": "48", "sc_threshold": "0"}
            audio = container.add_stream("aac", rate=48000)
            audio.layout = "mono"
            for index in range(16 * 12):
                if not has_video_gap or not 108 <= index < 114:
                    frame = av.VideoFrame(96, 64, "yuv420p")
                    for plane, value in zip(
                        frame.planes, (32 + index, 128, 128), strict=True
                    ):
                        plane.update(bytes([value]) * plane.buffer_size)
                    frame.pts = index
                    container.mux(source.encode(frame))
                samples = av.AudioFrame(format="fltp", layout="mono", samples=4000)
                samples.sample_rate = 48000
                samples.time_base = Fraction(1, 48000)
                samples.pts = 4000 * index
                samples.planes[0].update(bytes(samples.planes[0].buffer_size))
                container.mux(audio.encode(samples))
            container.mux(source.encode(None))
            container.mux(audio.encode(None))

        truncated = tmp_path / "beyond-end.mp4"
        with pytest.raises(RuntimeError, match="ends before the requested range"):
            await extract_clip(str(source_video), 14, 17, str(truncated))
        assert not truncated.exists()

        # 2) Capture every PUT to the resumable URL so we can assert on bytes/headers.
        captured = {"chunks": [], "content": b""}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["content"] = request.content
            captured["chunks"].append(
                {
                    "range": request.headers.get("Content-Range"),
                    "content_type": request.headers.get("Content-Type"),
                    "length": int(request.headers.get("Content-Length", "0")),
                }
            )
            # Tell Google "upload complete" on the first (and only) chunk so the
            # small compiled file returns with a 200 + file id.
            return httpx.Response(200, json={"id": "e2e-drive-id"})

        transport = httpx.MockTransport(handler)

        # 3) Build a TTT client mock that returns one pending request, tracks state.
        req_id = "e2e-00000000-0000-0000-0000-000000000001"
        ttt = MagicMock()
        ttt.ensure_signed_in = MagicMock(return_value=True)
        ttt.get_pending_clip_requests = MagicMock(
            return_value=[
                _build_request(
                    req_id=req_id,
                    recording_group_dir="game-e2e",
                    resumable_url="https://uploads.google.com/e2e-session-xyz",
                )
            ]
        )
        ttt.start_clip_request = MagicMock()
        ttt.fulfill_clip_request = MagicMock()

        # 4) Build the processor with real uploaders in the chain.
        config = _make_config()
        proc = ClipRequestProcessor(
            storage_path=str(tmp_path),
            config=config,
            work=TTTWorkSource(ttt, config.ttt),
            drive_uploader=MagicMock(),  # legacy path; must NOT be used
            ntfy_service=None,
            youtube_uploader=None,
        )

        # 6) Patch httpx.AsyncClient inside resumable_upload to use MockTransport.
        # Capture the real class before patching to avoid recursion.
        real_async_client = httpx.AsyncClient

        def mock_async_client_factory(*args, **kwargs):
            return real_async_client(transport=transport, timeout=10.0)

        with patch(
            "video_grouper.utils.resumable_upload.httpx.AsyncClient",
            side_effect=mock_async_client_factory,
        ):
            # 7) Drive the work directly: TTTPoller would have built a
            # ClipRequestTask from this payload and enqueued it; we test
            # the processor's per-item logic by calling process_item.
            payload = ttt.get_pending_clip_requests.return_value[0]
            await proc.process_item(ClipRequestTask(ttt_id=req_id, payload=payload))

        # 8) Verify the chain worked end-to-end:

        # TTT saw a start → fulfill transition
        ttt.start_clip_request.assert_called_once_with(req_id)
        ttt.fulfill_clip_request.assert_called_once()
        fulfilled_args = ttt.fulfill_clip_request.call_args
        assert fulfilled_args.args[0] == req_id
        # Fulfilled URL is derived from the mock Google response id
        assert "e2e-drive-id" in fulfilled_args.args[1]
        assert "2 clip(s)" in fulfilled_args.args[2]

        # Google endpoint received at least one PUT with the expected content type
        assert len(captured["chunks"]) >= 1, "No PUT reached the resumable endpoint"
        assert captured["chunks"][0]["content_type"] == "video/mp4"
        assert captured["chunks"][0]["length"] > 0
        with av.open(BytesIO(captured["content"])) as delivered:
            stream = delivered.streams.video[0]
            assert float(stream.duration * stream.time_base) == pytest.approx(
                10.0, abs=0.01
            )
            frames = list(delivered.decode(stream))
            assert [frame.pts for frame in frames] == sorted(
                {frame.pts for frame in frames}
            )
            # Exact frames from two cuts between keyframes, even with both labels blank.
            luma = [bytes(frame.planes[0])[0] for frame in frames]
            second_start = 114 if has_video_gap else 108
            assert luma == pytest.approx(
                [32 + index for index in [*range(12, 72), *range(second_start, 168)]],
                abs=3,
            )
            assert float(frames[60].pts * frames[60].time_base) == pytest.approx(
                5.5 if has_video_gap else 5.0, abs=0.01
            )
            sound = delivered.streams.audio[0]
            assert float(sound.duration * sound.time_base) == pytest.approx(
                10.0, abs=0.08
            )

        # Legacy drive_uploader was NOT used
        proc.drive_uploader.upload_and_share.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_footage_surfaces_via_ntfy(self, tmp_path):
        """When combined.mp4 is missing, processor notifies and leaves request alone."""
        # game_dir exists but has no combined.mp4
        (tmp_path / "game-missing").mkdir()

        ttt = MagicMock()
        ttt.ensure_signed_in = MagicMock(return_value=True)
        ttt.get_pending_clip_requests = MagicMock(
            return_value=[
                _build_request(
                    req_id="missing-req",
                    recording_group_dir="game-missing",
                    resumable_url="https://uploads.google.com/unused",
                )
            ]
        )
        ntfy = MagicMock()
        ntfy.send_notification = AsyncMock()

        config = _make_config()
        proc = ClipRequestProcessor(
            storage_path=str(tmp_path),
            config=config,
            work=TTTWorkSource(ttt, config.ttt),
            drive_uploader=MagicMock(),
            ntfy_service=ntfy,
            youtube_uploader=None,
        )

        import asyncio

        payload = ttt.get_pending_clip_requests.return_value[0]
        await proc.process_item(ClipRequestTask(ttt_id="missing-req", payload=payload))
        # Give the scheduled ntfy task a tick to run
        await asyncio.sleep(0)

        ttt.start_clip_request.assert_not_called()
        ttt.fulfill_clip_request.assert_not_called()
        ntfy.send_notification.assert_called()
