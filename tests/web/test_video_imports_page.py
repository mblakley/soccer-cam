"""The /imports page: import a downloaded game video for reels, and remove it."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import av
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from video_grouper.api_integrations.ttt_api import TTTApiError
from video_grouper.web.video_imports_page import build_router

VIDEO_ID = "0b8a3f5e-4c1d-4a8e-9f00-1234567890ab"
_REAL_AV_OPEN = av.open
_REAL_EXISTS = os.path.exists
_REAL_MAKEDIRS = os.makedirs


@pytest.fixture(autouse=True)
def real_av_and_files(mock_ffmpeg, mock_file_system):
    with (
        patch("av.open", _REAL_AV_OPEN),
        patch("os.path.exists", _REAL_EXISTS),
        patch("os.makedirs", _REAL_MAKEDIRS),
        patch(
            "video_grouper.web.video_imports_page.machine_id_or_none",
            return_value="m-1",
        ),
    ):
        yield


def _video(path, secs=3):
    with av.open(str(path), "w", format="mp4") as c:
        v = c.add_stream("libx264", rate=10)
        v.width, v.height, v.pix_fmt = 32, 32, "yuv420p"
        for i in range(secs * 10):
            f = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), "rgb24")
            f.pts = i
            for p in v.encode(f):
                c.mux(p)
        for p in v.encode(None):
            c.mux(p)
    return path


def _need(**kw):
    return {
        "video_id": VIDEO_ID,
        "provider": "youtube",
        "source_url": "https://www.youtube.com/watch?v=abc",
        "game_date": "2026-10-04",
        "opponent_name": "Rivals <b>",
        "clip_count": 2,
        "furthest_clip_end": 1830.0,
        "imported": False,
        **kw,
    }


@pytest.fixture
def ttt():
    c = MagicMock()
    c.ensure_signed_in.return_value = True
    c.list_video_imports.return_value = [_need()]
    return c


@pytest.fixture
def web(tmp_path, ttt):
    app = FastAPI()
    app.include_router(build_router(ttt, str(tmp_path / "storage")))
    return TestClient(app)


def test_the_page_lists_what_reels_need_with_an_import_form(web, ttt):
    page = web.get("/imports").text
    assert "2026-10-04 vs Rivals &lt;b&gt;" in page  # escaped
    assert "Needs importing" in page
    assert 'action="/imports"' in page
    assert "/static/soccer-cam.css" in page
    ttt.list_video_imports.assert_called_once_with("m-1")


def test_signed_out_says_how_to_sign_in(web, ttt):
    ttt.ensure_signed_in.return_value = False
    page = web.get("/imports").text
    assert "Sign in to Team Tech Tools" in page
    ttt.list_video_imports.assert_not_called()


def test_importing_copies_the_file_and_registers_it(web, ttt, tmp_path):
    src = _video(tmp_path / "game.mp4")
    resp = web.post(
        "/imports",
        data={"video_id": VIDEO_ID, "path": f'"{src}"', "offset": "1.5"},
        follow_redirects=True,
    )
    assert "Imported (0:03 long)" in resp.text
    assert (tmp_path / "storage" / "imports" / f"{VIDEO_ID}.mp4").is_file()
    (vid, machine, duration, offset), _ = ttt.register_video_import.call_args
    assert (vid, machine, offset) == (VIDEO_ID, "m-1", 1.5)
    assert duration == pytest.approx(3.0, abs=0.3)


def test_a_video_ttt_refuses_is_not_kept(web, ttt, tmp_path):
    src = _video(tmp_path / "short.mp4")
    ttt.register_video_import.side_effect = TTTApiError(
        "x",
        status_code=400,
        response_body='{"detail": "This file is shorter than the clips on it."}',
    )
    resp = web.post(
        "/imports",
        data={"video_id": VIDEO_ID, "path": str(src), "offset": "0"},
        follow_redirects=True,
    )
    assert "Not imported: This file is shorter than the clips on it." in resp.text
    assert not (tmp_path / "storage" / "imports" / f"{VIDEO_ID}.mp4").exists()


def test_a_file_that_is_not_a_video_is_refused(web, ttt, tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hi")
    resp = web.post(
        "/imports", data={"video_id": VIDEO_ID, "path": str(bad)}, follow_redirects=True
    )
    assert "isn&#x27;t a video file" in resp.text
    ttt.register_video_import.assert_not_called()


def test_remove_unregisters_and_deletes(web, ttt, tmp_path):
    src = _video(tmp_path / "game.mp4")
    web.post("/imports", data={"video_id": VIDEO_ID, "path": str(src)})
    ttt.list_video_imports.return_value = [_need(imported=True)]
    assert "Remove import" in web.get("/imports").text

    resp = web.post(
        "/imports/remove", data={"video_id": VIDEO_ID}, follow_redirects=True
    )
    assert "Import removed." in resp.text
    ttt.remove_video_import.assert_called_once_with(VIDEO_ID, "m-1")
    assert not (tmp_path / "storage" / "imports" / f"{VIDEO_ID}.mp4").exists()


def test_an_import_no_reel_needs_is_offered_for_removal(web, ttt, tmp_path):
    src = _video(tmp_path / "game.mp4")
    web.post("/imports", data={"video_id": VIDEO_ID, "path": str(src)})
    ttt.list_video_imports.return_value = []
    page = web.get("/imports").text
    assert "Other imported videos" in page
    assert VIDEO_ID in page


def test_a_refused_replacement_keeps_the_working_import(web, ttt, tmp_path):
    good = _video(tmp_path / "good.mp4", secs=4)
    web.post("/imports", data={"video_id": VIDEO_ID, "path": str(good)})
    kept = tmp_path / "storage" / "imports" / f"{VIDEO_ID}.mp4"
    before = kept.read_bytes()

    ttt.register_video_import.side_effect = TTTApiError("x", status_code=400)
    short = _video(tmp_path / "short.mp4", secs=1)
    web.post("/imports", data={"video_id": VIDEO_ID, "path": str(short)})

    assert kept.read_bytes() == before
    assert not list(kept.parent.glob("*.part"))


@pytest.mark.parametrize(
    "video_id, path, message",
    [
        ("../../config", "x.mp4", "Not a video id"),
        (VIDEO_ID, r"\\server\share\game.mp4", "network paths"),
        (VIDEO_ID, "//server/share/game.mp4", "network paths"),
    ],
)
def test_bad_ids_and_network_paths_are_refused_before_anything_happens(
    web, ttt, video_id, path, message
):
    resp = web.post(
        "/imports", data={"video_id": video_id, "path": path}, follow_redirects=True
    )
    assert message in resp.text
    ttt.register_video_import.assert_not_called()


def test_remove_refuses_a_bad_id_without_calling_the_server(web, ttt):
    resp = web.post(
        "/imports/remove", data={"video_id": "x/../../y"}, follow_redirects=True
    )
    assert "Not a video id" in resp.text
    ttt.remove_video_import.assert_not_called()


def test_the_mounted_page_refuses_a_cross_site_post(tmp_path):
    # The app's own Origin check guards the page's POSTs (no router-level check).
    from video_grouper.utils.config import TTTConfig
    from video_grouper.web.auth_server import create_app

    app = create_app(TTTConfig(), str(tmp_path))
    client = TestClient(app, base_url="http://localhost:8765")
    resp = client.post(
        "/imports",
        data={"video_id": VIDEO_ID, "path": "x.mp4"},
        headers={"Origin": "https://evil.example"},
    )
    assert resp.status_code == 403
