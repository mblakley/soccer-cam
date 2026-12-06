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
    UploadAbortedError,
    UploadSessionUnknownError,
    YouTubeUploader,
    _session_state,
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
        self.bodies: list = []

    def request(self, uri, method="GET", body=None, headers=None, **kwargs):
        self.log.append((method, uri, dict(headers or {})))
        self.bodies.append(body)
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


# ---------------------------------------------------------------------------
# Finding an earlier upload by its marker before uploading again
# ---------------------------------------------------------------------------

MARK = "soccercam-reel-00000000-0000-4000-8000-000000000001-abcdef0123456789"


def _channel():
    return (
        {"status": "200"},
        b'{"items": [{"contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]}',
    )


def _uploads(*ids, published="2026-12-06T09:00:00Z", next_page=None):
    import json as _json

    page = {
        "items": [
            {"contentDetails": {"videoId": i, "videoPublishedAt": published}}
            for i in ids
        ]
    }
    if next_page:
        page["nextPageToken"] = next_page
    return ({"status": "200"}, _json.dumps(page).encode())


def _videos(*videos):
    import json as _json

    return (
        {"status": "200"},
        _json.dumps(
            {
                "items": [
                    {"id": i, "snippet": {"tags": tags}, "status": {"uploadStatus": st}}
                    for i, tags, st in videos
                ]
            }
        ).encode(),
    )


def test_an_expired_session_whose_upload_is_on_the_channel_uploads_nothing(cut):
    """The final bytes went through, the answer was lost, and the session expired before the
    next run: 404 doesn't prove YouTube never took it. The tagged upload is found and used."""
    log: list = []
    up = _uploader(
        [
            ({"status": "404"}, b""),
            _channel(),
            _uploads("YTOTHER", "YTMINE"),
            _videos(("YTOTHER", ["x"], "processed"), ("YTMINE", [MARK], "processed")),
        ],
        log,
    )
    assert _upload(up, cut, session_uri=SESSION, marker=MARK) == "YTMINE"
    assert "POST" not in _methods(log)


def test_a_new_upload_carries_the_marker_when_the_channel_has_none(cut):
    log: list = []
    transport_responses = [
        _channel(),
        _uploads("YTOTHER"),
        _videos(("YTOTHER", ["x"], "processed")),
        ({"status": "200", "location": SESSION}, b""),
        ({"status": "200"}, b'{"id": "YTNEW0001"}'),
    ]
    up = _uploader(transport_responses, log)
    assert _upload(up, cut, marker=MARK) == "YTNEW0001"
    assert _methods(log) == ["GET", "GET", "GET", "POST", "PUT"]
    post_body = up.youtube._http.bodies[3]
    assert MARK in str(post_body)


def test_a_rejected_or_excluded_earlier_upload_is_not_used(cut):
    """A tagged video YouTube rejected, or one the caller excludes (the version a re-render
    replaces), is left alone and a new upload is made."""
    log: list = []
    up = _uploader(
        [
            _channel(),
            _uploads("YTREJ", "YTOLD"),
            _videos(("YTREJ", [MARK], "rejected"), ("YTOLD", [MARK], "processed")),
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "200"}, b'{"id": "YTNEW0002"}'),
        ],
        log,
    )
    assert _upload(up, cut, marker=MARK, exclude_ids={"YTOLD"}) == "YTNEW0002"


def test_a_channel_that_cant_be_read_uploads_nothing(cut):
    log: list = []
    up = _uploader([_channel(), ({"status": "500"}, b"")], log)
    with pytest.raises(UploadSessionUnknownError):
        _upload(up, cut, marker=MARK)
    assert "POST" not in _methods(log)


def test_an_uncertain_attempt_looks_again_before_uploading(cut):
    """Nothing tagged yet on the first look: a new upload can take a moment to show in the
    uploads playlist, so it looks again after a wait and finds it."""
    log: list = []
    up = _uploader(
        [
            _channel(),
            _uploads("YTOTHER"),
            _videos(("YTOTHER", ["x"], "processed")),
            _channel(),
            _uploads("YTLATE", "YTOTHER"),
            _videos(("YTLATE", [MARK], "uploaded"), ("YTOTHER", ["x"], "processed")),
        ],
        log,
    )
    with patch("video_grouper.utils.youtube_upload.time.sleep") as sleep:
        assert _upload(up, cut, marker=MARK, scan_waits=(40.0, 40.0)) == "YTLATE"
    sleep.assert_called_once_with(40.0)
    assert "POST" not in _methods(log)


def test_the_scan_stops_at_uploads_older_than_the_attempt(cut):
    from datetime import UTC, datetime

    log: list = []
    up = _uploader(
        [
            _channel(),
            _uploads("YTOLD1", published="2026-11-01T00:00:00Z", next_page="p2"),
            _videos(("YTOLD1", ["x"], "processed")),
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "200"}, b'{"id": "YTNEW0003"}'),
        ],
        log,
    )
    since = datetime(2026, 12, 6, tzinfo=UTC)
    assert _upload(up, cut, marker=MARK, scan_since=since) == "YTNEW0003"
    assert _methods(log) == ["GET", "GET", "GET", "POST", "PUT"]  # no second page


# ---------------------------------------------------------------------------
# The status query's answers
# ---------------------------------------------------------------------------


class _Http:
    def __init__(self, status, content=b"", **headers):
        self.answer = ({"status": str(status), **headers}, content)

    def request(self, *_a, **_kw):
        from httplib2 import Response

        head, content = self.answer
        return Response(head), content


@pytest.mark.parametrize(
    "answer",
    [
        _Http(308, range="bytes=0-abc"),  # malformed
        _Http(308, range="bytes=0-999"),  # past the end of a 300-byte file
        _Http(308, range="bytes=5-99"),  # not from the start
        _Http(200, b"[1, 2]"),  # not a video
        _Http(200, b'{"kind": "youtube#video"}'),  # no id
    ],
)
def test_a_status_answer_that_doesnt_make_sense_is_unknown(answer):
    with pytest.raises(UploadSessionUnknownError):
        _session_state(answer, SESSION, 300)


def test_a_busy_youtube_says_how_long_to_wait():
    with pytest.raises(UploadSessionUnknownError) as err:
        _session_state(_Http(503, **{"retry-after": "120"}), SESSION, 300)
    assert err.value.retry_after == 120.0


def test_a_caller_that_lost_the_work_stops_the_upload_between_chunks(cut):
    """on_progress raising UploadAbortedError stops before the next chunk is sent; the session
    stays saved for later."""
    log: list = []
    up = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "308", "range": "bytes=0-99"}, b""),
        ],
        log,
    )

    def lost(_pct):
        raise UploadAbortedError("claim ended", conflict=True)

    with pytest.raises(UploadAbortedError):
        _upload(up, cut, on_progress=lost, on_session=lambda _u: None, chunk_size=100)
    assert _methods(log) == ["POST", "PUT"]  # one chunk, then stopped
