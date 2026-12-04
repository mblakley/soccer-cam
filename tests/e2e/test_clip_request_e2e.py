"""Exercise TTT polling, the disk-backed queue, media extraction and delivery.

TTT and Drive use local HTTP transports. A test YouTube uploader records the
encoded video it receives. No network or camera is needed.

Marked `e2e` so it doesn't run in the regular unit sweep. Use:
    uv run pytest tests/e2e/test_clip_request_e2e.py -m e2e -v
"""

import asyncio
import json
import time
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import av
import httpx
import pytest

from video_grouper.api_integrations.ttt_api import TTTApiClient, saved_session_path
from video_grouper.integrations.work.sources.ttt import TTTWorkSource
from video_grouper.task_processors.clip_request_processor import ClipRequestProcessor
from video_grouper.task_processors.recording_locator import MatchInfo
from video_grouper.task_processors.tasks.clip.clip_request_task import ClipRequestTask
from video_grouper.task_processors.ttt_poller import TTTPoller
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


def _unsigned_jwt(claims: dict) -> str:
    """A JWT-shaped token: the install reads its user id (``sub``) from it."""
    import base64

    def part(obj):
        raw = json.dumps(obj).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return f"{part({'alg': 'none'})}.{part(claims)}.sig"


E2E_TOKEN = _unsigned_jwt({"sub": "e2e-user"})


class TestClipRequestEndToEnd:
    @pytest.mark.parametrize(
        ("delivery_method", "has_video_gap", "start_status"),
        [
            pytest.param("external_storage", False, "pending", id="drive"),
            pytest.param("external_storage", True, "pending", id="drive-with-gap"),
            pytest.param("youtube", False, "pending", id="youtube"),
            pytest.param("youtube", False, "in_progress", id="youtube-resume"),
            pytest.param("youtube", False, "cancelled", id="cancelled-after-poll"),
            pytest.param(
                "external_storage", False, "fulfilled", id="fulfilled-after-poll"
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_clip_delivery_full_flow(
        self, tmp_path, delivery_method, has_video_gap, start_status
    ):
        """Deliver the requested footage or skip a job that closed after polling."""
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

        drive_requests = []
        youtube_bytes = []

        def drive_handler(request: httpx.Request) -> httpx.Response:
            drive_requests.append(request)
            return httpx.Response(200, json={"id": "e2e-drive-id"})

        def youtube_upload(path, title, description, tags, privacy_status, **_):
            assert privacy_status == "unlisted"
            youtube_bytes.append(Path(path).read_bytes())
            return "e2e-youtube-id"

        req_id = str(uuid4())
        resumable_url = "https://uploads.example.test/e2e-session"
        payload = _build_request(req_id, game_dir.name, resumable_url)
        payload["delivery_method"] = delivery_method
        if delivery_method == "youtube":
            del payload["upload"]
        events = []
        fulfillment = []

        def ttt_handler(request: httpx.Request) -> httpx.Response:
            endpoint = (request.method, request.url.path)
            events.append(endpoint)
            assert request.headers["Authorization"] == f"Bearer {E2E_TOKEN}"
            if endpoint == ("GET", "/api/internal/device-link/clip-requests"):
                return httpx.Response(200, json=[payload])
            if endpoint == ("PATCH", f"/api/clip-requests/{req_id}/start"):
                if start_status != "pending":
                    detail = f"Cannot start a request with status '{start_status}'. Must be 'pending'."
                    return httpx.Response(400, json={"detail": detail})
                return httpx.Response(200, json={"id": req_id, "status": "in_progress"})
            if endpoint == ("GET", f"/api/clip-requests/{req_id}"):
                return httpx.Response(
                    200,
                    json={
                        "id": req_id,
                        "status": start_status,
                        "camera_manager": {"user_id": "e2e-user"},
                    },
                )
            if endpoint == ("PATCH", f"/api/clip-requests/{req_id}/fulfill"):
                fulfillment.append(json.loads(request.content))
                return httpx.Response(200, json={"id": req_id, "status": "fulfilled"})
            raise AssertionError(f"Unexpected TTT request: {endpoint}")

        api_base_url = "https://ttt.example.test"
        session_path = saved_session_path(tmp_path, api_base_url)
        session_path.parent.mkdir()
        session_path.write_text(
            json.dumps(
                {
                    "api_base_url": api_base_url,
                    "access_token": E2E_TOKEN,
                    "expires_at": time.time() + 3600,
                }
            ),
            encoding="utf-8",
        )
        ttt = TTTApiClient(api_base_url, str(tmp_path))
        ttt._http.close()
        drive_transport = httpx.MockTransport(drive_handler)
        youtube_uploader = MagicMock()
        youtube_uploader.upload_video.side_effect = youtube_upload
        config = _make_config()
        work = TTTWorkSource(ttt, config.ttt)
        proc = ClipRequestProcessor(
            storage_path=str(tmp_path),
            config=config,
            work=work,
            drive_uploader=MagicMock(),
            youtube_uploader=youtube_uploader,
        )
        poller = TTTPoller(
            str(tmp_path), config, work=work, clip_request_processor=proc
        )

        real_async_client = httpx.AsyncClient
        with (
            httpx.Client(transport=httpx.MockTransport(ttt_handler)) as api_http,
            patch(
                "video_grouper.utils.resumable_upload.httpx.AsyncClient",
                side_effect=lambda **kwargs: real_async_client(
                    **kwargs, transport=drive_transport
                ),
            ),
        ):
            ttt._http = api_http
            await proc.start()
            try:
                await poller.discover_work()
                await asyncio.wait_for(proc._queue.join(), timeout=15)
            finally:
                await proc.stop()

        expected_events = [
            ("GET", "/api/internal/device-link/clip-requests"),
            ("PATCH", f"/api/clip-requests/{req_id}/start"),
        ]
        if start_status != "pending":
            # TTT refused the start: the install asks the request's status (SC-L21).
            expected_events.append(("GET", f"/api/clip-requests/{req_id}"))
        proc.drive_uploader.upload_and_share.assert_not_called()
        if start_status in {"fulfilled", "cancelled"}:
            assert events == expected_events
            assert not drive_requests and not youtube_bytes and not fulfillment
            return

        assert events == [
            *expected_events,
            ("PATCH", f"/api/clip-requests/{req_id}/fulfill"),
        ]
        (fulfilled,) = fulfillment
        assert "2 clip(s)" in fulfilled["fulfilled_notes"]
        if delivery_method == "youtube":
            assert not drive_requests
            (encoded,) = youtube_bytes
            assert fulfilled["fulfilled_url"] == "https://youtu.be/e2e-youtube-id"
        else:
            assert not youtube_bytes
            (upload,) = drive_requests
            assert upload.method == "PUT" and str(upload.url) == resumable_url
            assert upload.headers["Content-Type"] == "video/mp4"
            encoded = upload.content
            assert (
                upload.headers["Content-Range"]
                == f"bytes 0-{len(encoded) - 1}/{len(encoded)}"
            )
            assert (
                fulfilled["fulfilled_url"]
                == "https://drive.google.com/file/d/e2e-drive-id/view"
            )

        with av.open(BytesIO(encoded)) as delivered:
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

    @pytest.mark.asyncio
    async def test_missing_footage_surfaces_via_ntfy(self, tmp_path):
        """A game without trimmed footage stays pending and notifies the manager."""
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

        payload = ttt.get_pending_clip_requests.return_value[0]
        await proc.process_item(ClipRequestTask(ttt_id="missing-req", payload=payload))
        # Give the scheduled ntfy task a tick to run
        await asyncio.sleep(0)

        ttt.start_clip_request.assert_not_called()
        ttt.fulfill_clip_request.assert_not_called()
        ntfy.send_notification.assert_called()
