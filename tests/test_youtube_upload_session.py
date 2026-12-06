"""The resumable upload session is saved before any video byte is sent, so a stop after YouTube
accepted the upload never leads to a second upload.

googleapiclient opens the session and sends the first chunk in one ``next_chunk`` call, and a
highlight reel fits in one chunk: without saving the session first, a process that dies after
YouTube took the video (before the id came back or was saved) could only start a new upload.

These run the real ``videos().insert`` request and googleapiclient's real resumable upload code
over a scripted HTTP transport (googleapiclient's ``HttpMockSequence``), so the requests checked
are the ones that would go to YouTube. YouTube itself is simulated.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from googleapiclient.discovery import build
from googleapiclient.http import HttpMockSequence

from video_grouper.utils.youtube_upload import (
    UploadSessionUnknownError,
    YouTubeUploader,
)

SESSION = "https://upload.example/session-1"


@pytest.fixture(autouse=True)
def mock_file_system():
    yield  # real files: MediaFileUpload reads the cut


class _Crash(BaseException):
    """The process dying (not an Exception: nothing catches it)."""


class _Transport(HttpMockSequence):
    def __init__(self, responses, log):
        super().__init__(responses)
        self.log = log

    def request(self, uri, method="GET", body=None, headers=None, **kwargs):
        self.log.append((method, uri, dict(headers or {})))
        return super().request(uri, method=method, body=body, headers=headers, **kwargs)


def _uploader(responses, log) -> YouTubeUploader:
    up = YouTubeUploader.__new__(YouTubeUploader)
    up.credentials_file = "c.json"
    up.token_file = "t.json"
    up.skip_upload = False
    up._long_uploads_status = "allowed"
    up.youtube = build(
        "youtube",
        "v3",
        http=_Transport(responses, log),
        static_discovery=True,
        cache_discovery=False,
    )
    return up


@pytest.fixture
def cut(tmp_path):
    path = tmp_path / "Reel.mp4"
    path.write_bytes(b"\x00" * 300)
    return str(path)


def _upload(up, cut, **kw):
    with patch.object(up, "_confirm_upload_settled", return_value="processed"):
        return up.upload_video(cut, "Reel", "desc", **kw)


def _methods(log):
    return [method for method, _, _ in log]


def test_youtube_took_it_then_the_process_died_the_next_run_uploads_nothing(cut):
    log: list = []
    saved: list[str] = []

    def note_session(uri):
        saved.append(uri)
        log.append(("SAVED", uri, {}))

    def die(_video_id):
        raise _Crash()  # after YouTube accepted, before the id is saved

    first = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "200"}, b'{"id": "YTSESSION01"}'),
        ],
        log,
    )
    with pytest.raises(_Crash):
        _upload(first, cut, on_session=note_session, on_video_id=die)
    # The session was saved after YouTube opened it and before any byte was sent.
    assert _methods(log) == ["POST", "SAVED", "PUT"]
    assert saved == [SESSION]

    log.clear()
    second = _uploader([({"status": "200"}, b'{"id": "YTSESSION01"}')], log)
    assert _upload(second, cut, session_uri=SESSION, on_session=note_session) == (
        "YTSESSION01"
    )
    # One status query on the saved session; no new upload.
    ((method, uri, headers),) = log
    assert (method, uri) == ("PUT", SESSION)
    assert headers["Content-Range"] == "bytes */300"


def test_a_session_partly_sent_continues_where_youtube_has_it(cut):
    log: list = []
    up = _uploader(
        [
            ({"status": "308", "range": "bytes=0-99"}, b""),
            ({"status": "200"}, b'{"id": "YTSESSION02"}'),
        ],
        log,
    )
    assert _upload(up, cut, session_uri=SESSION) == "YTSESSION02"
    assert _methods(log) == ["PUT", "PUT"]
    assert log[1][1] == SESSION
    assert log[1][2]["Content-Range"] == "bytes 100-299/300"


def test_an_expired_session_starts_a_new_upload(cut):
    log: list = []
    saved: list[str] = []
    up = _uploader(
        [
            ({"status": "404"}, b""),
            ({"status": "200", "location": "https://upload.example/session-2"}, b""),
            ({"status": "200"}, b'{"id": "YTSESSION03"}'),
        ],
        log,
    )
    assert _upload(up, cut, session_uri=SESSION, on_session=saved.append) == (
        "YTSESSION03"
    )
    assert _methods(log) == ["PUT", "POST", "PUT"]
    assert saved == ["https://upload.example/session-2"]


def test_a_session_whose_state_is_unknown_uploads_nothing(cut):
    log: list = []
    up = _uploader([({"status": "503"}, b"")], log)
    with pytest.raises(UploadSessionUnknownError):
        _upload(up, cut, session_uri=SESSION)
    assert _methods(log) == ["PUT"]  # the status query only


def test_a_session_that_cannot_be_saved_sends_no_video(cut):
    log: list = []

    def cannot_save(_uri):
        raise OSError("disk full")

    up = _uploader([({"status": "200", "location": SESSION}, b"")], log)
    assert _upload(up, cut, on_session=cannot_save) is None
    assert _methods(log) == ["POST"]  # the session was opened; no byte of video went
