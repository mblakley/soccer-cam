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


# ---------------------------------------------------------------------------
# A scan answers only once it reached its floor; unknown is never "present"
# ---------------------------------------------------------------------------


def _pages(count, marker_on_last=None, published="2026-12-06T09:00:00Z"):
    """``count`` pages of the uploads playlist (each with its videos.list answer); the last
    holds ``marker_on_last``'s upload if given."""
    responses = []
    for n in range(count):
        last = n == count - 1
        vid = "YTMINE" if last and marker_on_last else f"YT{n:03d}"
        responses.append(
            _uploads(vid, published=published, next_page=None if last else f"p{n + 1}")
        )
        tags = [marker_on_last] if last and marker_on_last else ["x"]
        responses.append(_videos((vid, tags, "processed")))
    return responses


def test_without_a_floor_the_scan_reads_the_whole_uploads_playlist(cut):
    """No time to stop at: it reads to the end (within its share of the day's quota)."""
    log: list = []
    up = _uploader([_channel(), *_pages(6, marker_on_last=MARK)], log)
    assert _upload(up, cut, marker=MARK) == "YTMINE"
    assert "POST" not in _methods(log)


def test_with_a_floor_the_scan_goes_past_any_page_count_to_reach_it(cut):
    from datetime import UTC, datetime

    log: list = []
    up = _uploader([_channel(), *_pages(42, marker_on_last=MARK)], log)
    since = datetime(2026, 12, 6, tzinfo=UTC)
    assert _upload(up, cut, marker=MARK, scan_since=since) == "YTMINE"
    assert "POST" not in _methods(log)


def test_a_scan_that_fails_before_its_floor_uploads_nothing(cut):
    log: list = []
    up = _uploader([_channel(), *_pages(3)[:4], ({"status": "500"}, b"")], log)
    with pytest.raises(UploadSessionUnknownError):
        _upload(up, cut, marker=MARK)
    assert "POST" not in _methods(log)


def test_a_finished_session_whose_video_is_excluded_is_not_used(cut):
    """The saved session finished as a video this render must not settle with (rejected, or
    the one a re-render replaces): it is set aside and the channel is searched as usual."""
    log: list = []
    up = _uploader(
        [
            ({"status": "200"}, b'{"id": "YTOLD"}'),
            _channel(),
            _uploads("YTOLD"),
            _videos(("YTOLD", [MARK], "processed")),
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "200"}, b'{"id": "YTNEW0004"}'),
        ],
        log,
    )
    assert (
        _upload(up, cut, session_uri=SESSION, marker=MARK, exclude_ids={"YTOLD"})
        == "YTNEW0004"
    )


def test_a_reel_whose_processing_check_got_no_answer_is_unknown_not_uploaded(cut):
    """Every status check failed (network, quota): a reel is never taken as present, which
    could publish a video YouTube rejected. A game keeps its old behaviour."""
    log: list = []
    responses = [
        ({"status": "200", "location": SESSION}, b""),
        ({"status": "200"}, b'{"id": "YTQUIET1"}'),
    ]
    up = _uploader(list(responses), log)
    with patch.object(up, "_confirm_upload_settled", return_value="unknown"):
        with pytest.raises(UploadSessionUnknownError):
            up.upload_video(cut, "Reel", "desc", strict=True)
    game = _uploader(list(responses), [])
    with patch.object(game, "_confirm_upload_settled", return_value="unknown"):
        assert game.upload_video(cut, "Game", "desc") == "YTQUIET1"


def test_a_saved_id_whose_check_got_no_answer_is_unknown():
    up = YouTubeUploader.__new__(YouTubeUploader)
    up.youtube = object()

    def all_fail(_video_id):
        return "unknown"

    with patch.object(up, "_confirm_upload_settled", side_effect=all_fail):
        with pytest.raises(UploadSessionUnknownError):
            up.confirm_upload("YTSAVED")


def test_every_status_check_failing_is_unknown():
    class _Down:
        def videos(self):
            raise ConnectionError("offline")

    up = YouTubeUploader.__new__(YouTubeUploader)
    up.youtube = _Down()
    with patch("video_grouper.utils.youtube_upload.time.sleep"):
        assert up._confirm_upload_settled("YTX") == "unknown"


def test_a_strict_upload_interrupted_mid_session_is_unknown_not_failed(cut):
    """The last chunk's answer was lost: the bytes may have arrived. A reel probes the session
    later instead of being failed (and cut and uploaded again)."""
    responses = [
        ({"status": "200", "location": SESSION}, b""),
        ({"status": "500"}, b"server error"),
    ]
    with pytest.raises(UploadSessionUnknownError):
        _upload(_uploader(list(responses), []), cut, strict=True)
    assert _upload(_uploader(list(responses), []), cut) is None  # a game: unchanged


@pytest.mark.parametrize(
    "answer",
    [
        _Http(308, range="bytes=0-299"),  # every byte, yet no video
        _Http(200, b'{"id": ""}'),  # an empty id
        _Http(200, b'{"id": "   "}'),
    ],
)
def test_more_status_answers_that_are_unknown(answer):
    with pytest.raises(UploadSessionUnknownError):
        _session_state(answer, SESSION, 300)


def test_a_partial_session_that_says_wait_is_waited_for():
    with pytest.raises(UploadSessionUnknownError) as err:
        _session_state(
            _Http(308, range="bytes=0-99", **{"retry-after": "30"}), SESSION, 300
        )
    assert err.value.retry_after == 30.0


def test_chunks_are_sized_to_the_measured_rate_in_256k_units():
    from video_grouper.utils.youtube_upload import CHUNK_UNIT, adaptive_chunk

    ceiling = 8 * 1024 * 1024
    assert adaptive_chunk(2_000, 120, ceiling) == CHUNK_UNIT  # 16 kbps: the smallest
    assert (
        adaptive_chunk(6_000, 120, ceiling) == 2 * CHUNK_UNIT
    )  # 48 kbps: 720 kB fits 2
    assert adaptive_chunk(1e9, 120, ceiling) == ceiling
    mid = adaptive_chunk(20_000, 120, ceiling)  # 2.4 MB in 120 s
    assert mid % CHUNK_UNIT == 0 and mid <= 20_000 * 120


def _put_sizes(log) -> list[int]:
    sizes = []
    for method, _uri, headers in log:
        if method == "PUT" and "Content-Range" in headers:
            span = headers["Content-Range"].split()[1].split("/")[0]
            if span != "*":
                first, last = span.split("-")
                sizes.append(int(last) - int(first) + 1)
    return sizes


def test_every_chunk_of_a_session_is_one_size_but_the_last(cut, tmp_path):
    """The resumable protocol expects every chunk but the last to be the same size: the rate
    measured on one session sizes the next session's chunks, never this one's."""
    from video_grouper.utils.youtube_upload import CHUNK_UNIT

    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (10 * CHUNK_UNIT))
    log: list = []
    chunk_sizes: list[int] = []
    up = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "308", "range": f"bytes=0-{4 * CHUNK_UNIT - 1}"}, b""),
            ({"status": "308", "range": f"bytes=0-{8 * CHUNK_UNIT - 1}"}, b""),
            ({"status": "200"}, b'{"id": "YTEVEN01"}'),
        ],
        log,
    )
    assert (
        _upload(
            up,
            str(big),
            chunk_size=8 * CHUNK_UNIT,
            chunk_seconds=120.0,
            on_chunk_size=chunk_sizes.append,
        )
        == "YTEVEN01"
    )
    assert _put_sizes(log) == [4 * CHUNK_UNIT, 4 * CHUNK_UNIT, 2 * CHUNK_UNIT]
    assert chunk_sizes == [4 * CHUNK_UNIT]  # kept with the session by the caller

    # The next session on this uploader is sized from the measured rate (fast here: the
    # ceiling), and stays that size throughout.
    log.clear()
    up.youtube = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "200"}, b'{"id": "YTEVEN02"}'),
        ],
        log,
    ).youtube
    assert (
        _upload(up, str(big), chunk_size=8 * CHUNK_UNIT, chunk_seconds=120.0)
        == "YTEVEN02"
    )
    assert _put_sizes(log)[0] == 8 * CHUNK_UNIT


def test_a_resumed_session_keeps_the_chunk_size_it_was_opened_with(tmp_path):
    from video_grouper.utils.youtube_upload import CHUNK_UNIT

    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (10 * CHUNK_UNIT))
    log: list = []
    up = _uploader(
        [
            ({"status": "308", "range": f"bytes=0-{2 * CHUNK_UNIT - 1}"}, b""),
            ({"status": "308", "range": f"bytes=0-{4 * CHUNK_UNIT - 1}"}, b""),
            ({"status": "308", "range": f"bytes=0-{6 * CHUNK_UNIT - 1}"}, b""),
            ({"status": "308", "range": f"bytes=0-{8 * CHUNK_UNIT - 1}"}, b""),
            ({"status": "200"}, b'{"id": "YTKEPT01"}'),
        ],
        log,
    )
    up._measured_bps = 1e9  # a fast line now: a new session would use the ceiling
    assert (
        _upload(
            up,
            str(big),
            session_uri=SESSION,
            session_resumable=True,
            session_chunk=2 * CHUNK_UNIT,
            chunk_size=8 * CHUNK_UNIT,
            chunk_seconds=120.0,
        )
        == "YTKEPT01"
    )
    assert _put_sizes(log) == [2 * CHUNK_UNIT] * 4


# ---------------------------------------------------------------------------
# Every request on a session is fenced; quota and answers without a video are unknown
# ---------------------------------------------------------------------------


def test_the_first_chunk_is_fenced_between_opening_the_session_and_sending(cut):
    """A claim lost while the channel was scanned: the session may open, but no byte of video
    is sent without a fresh accepted report."""
    log: list = []
    fenced: list[int] = []

    def refused(pct):
        fenced.append(pct)
        raise UploadAbortedError("claim ended", conflict=True)

    up = _uploader([({"status": "200", "location": SESSION}, b"")], log)
    with pytest.raises(UploadAbortedError):
        _upload(up, cut, on_session=lambda _u: None, before_chunk=refused)
    assert _methods(log) == ["POST"]
    assert fenced == [0]


def test_every_later_chunk_and_a_resumed_one_is_fenced_too(cut, tmp_path):
    from video_grouper.utils.youtube_upload import CHUNK_UNIT

    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (2 * CHUNK_UNIT))
    log: list = []
    fenced: list[int] = []
    up = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "308", "range": f"bytes=0-{CHUNK_UNIT - 1}"}, b""),
            ({"status": "200"}, b'{"id": "YTFENCED1"}'),
        ],
        log,
    )
    assert (
        _upload(
            up,
            str(big),
            on_session=lambda _u: None,
            before_chunk=fenced.append,
            chunk_size=CHUNK_UNIT,
        )
        == "YTFENCED1"
    )
    assert fenced == [0, 50]

    log.clear()
    resumed: list[int] = []
    again = _uploader(
        [
            ({"status": "308", "range": f"bytes=0-{CHUNK_UNIT - 1}"}, b""),
            ({"status": "200"}, b'{"id": "YTFENCED2"}'),
        ],
        log,
    )
    assert (
        _upload(
            again,
            str(big),
            session_uri=SESSION,
            session_resumable=True,
            before_chunk=resumed.append,
            chunk_size=CHUNK_UNIT,
        )
        == "YTFENCED2"
    )
    # The status query on the saved session is a request on it too: fenced first.
    assert resumed == [0, 50]


def test_a_strict_upload_answered_without_a_video_is_unknown(cut):
    responses = [
        ({"status": "200", "location": SESSION}, b""),
        ({"status": "200"}, b"{}"),
    ]
    with pytest.raises(UploadSessionUnknownError):
        _upload(_uploader(list(responses), []), cut, strict=True)


def test_quota_running_out_mid_upload_is_unknown_until_it_resets(cut):
    """The session is open and may hold the video: probed once the quota is back, never
    uploaded again on a guess (and never failed)."""
    quota = b'{"error": {"errors": [{"reason": "quotaExceeded"}]}}'
    responses = [
        ({"status": "200", "location": SESSION}, b""),
        ({"status": "403"}, quota),
    ]
    with pytest.raises(UploadSessionUnknownError) as err:
        _upload(_uploader(list(responses), []), cut, strict=True)
    assert err.value.retry_after and err.value.retry_after > 60


def test_a_scan_out_of_quota_waits_for_the_reset(cut):
    quota = b'{"error": {"errors": [{"reason": "quotaExceeded"}]}}'
    up = _uploader([_channel(), ({"status": "403"}, quota)], [])
    with pytest.raises(UploadSessionUnknownError) as err:
        _upload(up, cut, marker=MARK)
    assert err.value.retry_after and err.value.retry_after > 60


def test_the_quota_resets_at_midnight_pacific():
    from datetime import UTC, datetime

    from video_grouper.utils.youtube_upload import seconds_to_quota_reset

    # 07:59 UTC on a winter day is 23:59 in Los Angeles: a minute to go, plus a minute.
    assert seconds_to_quota_reset(datetime(2026, 12, 6, 7, 59, tzinfo=UTC)) == 120


def test_retry_after_as_an_http_date():
    from datetime import UTC, datetime, timedelta
    from email.utils import format_datetime

    from video_grouper.utils.youtube_upload import _retry_after

    when = format_datetime(datetime.now(UTC) + timedelta(seconds=90), usegmt=True)
    assert 80 <= _retry_after({"retry-after": when}) <= 91


def test_a_chunk_sent_again_after_youtube_kept_none_of_it_is_fenced_again(cut):
    """The first chunk was answered 308 with nothing received: googleapiclient sends it again,
    and that request waits for a fresh accepted report too."""
    log: list = []
    fenced: list[int] = []
    up = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "308"}, b""),
            ({"status": "200"}, b'{"id": "YTAGAIN0001"}'),
        ],
        log,
    )
    assert (
        _upload(up, cut, on_session=lambda _u: None, before_chunk=fenced.append)
        == "YTAGAIN0001"
    )
    assert _methods(log) == ["POST", "PUT", "PUT"]
    assert fenced == [0, 0]


def test_the_quota_reset_across_the_end_of_daylight_saving():
    from datetime import UTC, datetime

    from video_grouper.utils.youtube_upload import seconds_to_quota_reset

    # 2026-11-01 01:30 PDT; midnight is 00:00 PST on 2026-11-02, 23.5 hours later.
    now = datetime(2026, 11, 1, 8, 30, tzinfo=UTC)
    assert seconds_to_quota_reset(now) == 23.5 * 3600 + 60


# ---------------------------------------------------------------------------
# What the transport may do beneath the fence; live 308 answers
# ---------------------------------------------------------------------------


def _authorized_uploader(responses, log, *, expiry=None, refreshed=None):
    """An uploader on google-auth's AuthorizedHttp (as signed in for real), whose token
    refresh is recorded in ``log`` and needs no network."""
    import google_auth_httplib2
    from google.oauth2.credentials import Credentials

    creds = Credentials(
        token="old",
        refresh_token="r",
        token_uri="https://oauth2.example/token",
        client_id="c",
        client_secret="s",
        expiry=expiry,
    )

    def refresh(_request):
        log.append(("REFRESH", "", {}))
        creds.token = "new"
        creds.expiry = None

    creds.refresh = refresh
    up = _uploader([], log)
    up.youtube = build(
        "youtube",
        "v3",
        http=google_auth_httplib2.AuthorizedHttp(
            creds, http=_Transport(responses, log)
        ),
        static_discovery=True,
        cache_discovery=False,
    )
    return up


def test_a_401_on_a_chunk_is_not_sent_again_beneath_the_fence(cut):
    """google-auth answers a 401 by refreshing the token and sending the same PUT again, with
    no report in between. On the upload session a 401 is an unknown outcome instead: the
    session is probed again later, through the fence."""
    log: list = []
    fenced: list[int] = []
    up = _authorized_uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "401"}, b'{"error": {"code": 401}}'),
            ({"status": "200"}, b'{"id": "YTREPLAYED1"}'),
        ],
        log,
    )
    with pytest.raises(UploadSessionUnknownError):
        _upload(
            up,
            cut,
            on_session=lambda _u: None,
            before_chunk=fenced.append,
            strict=True,
        )
    assert _methods(log).count("PUT") == 1
    assert fenced == [0]


def test_a_token_about_to_expire_is_refreshed_before_the_fence(cut):
    from datetime import datetime, timedelta

    log: list = []
    up = _authorized_uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "200"}, b'{"id": "YTFRESH0001"}'),
        ],
        log,
        # Inside the refresh margin, outside google-auth's own (3m45s): only a refresh made
        # before the request would catch it.
        expiry=datetime.utcnow() + timedelta(minutes=4, seconds=30),
    )
    assert (
        _upload(
            up,
            cut,
            on_session=lambda _u: None,
            before_chunk=lambda _p: log.append(("FENCE", "", {})),
        )
        == "YTFRESH0001"
    )
    order = _methods(log)
    assert order.index("REFRESH") < order.index("FENCE") < order.index("PUT")


def test_the_status_query_on_a_saved_session_waits_for_the_fence(cut):
    """The resume's status query is a PUT on the session: a refused report sends nothing."""
    log: list = []

    def refuse(_pct):
        raise UploadAbortedError("refused", conflict=True)

    up = _uploader([({"status": "308", "range": "bytes=0-99"}, b"")], log)
    with pytest.raises(UploadAbortedError):
        _upload(
            up, cut, session_uri=SESSION, session_resumable=True, before_chunk=refuse
        )
    assert _methods(log) == []


def test_a_live_308_asking_to_wait_is_waited_out(cut, tmp_path):
    from video_grouper.utils.youtube_upload import CHUNK_UNIT

    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (3 * CHUNK_UNIT))
    log: list = []
    up = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            (
                {
                    "status": "308",
                    "range": f"bytes=0-{CHUNK_UNIT - 1}",
                    "retry-after": "7",
                },
                b"",
            ),
            ({"status": "200"}, b'{"id": "YTWAITED001"}'),
        ],
        log,
    )
    slept: list[float] = []
    with patch("video_grouper.utils.youtube_upload.time.sleep", slept.append):
        assert _upload(up, str(big), chunk_size=CHUNK_UNIT) == "YTWAITED001"
    assert slept == [7.0]


def test_a_live_308_asking_for_a_long_wait_stops_until_then(cut, tmp_path):
    from video_grouper.utils.youtube_upload import CHUNK_UNIT

    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (3 * CHUNK_UNIT))
    log: list = []
    up = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            (
                {
                    "status": "308",
                    "range": f"bytes=0-{CHUNK_UNIT - 1}",
                    "retry-after": "600",
                },
                b"",
            ),
        ],
        log,
    )
    with pytest.raises(UploadSessionUnknownError) as err:
        _upload(up, str(big), chunk_size=CHUNK_UNIT, strict=True)
    assert err.value.retry_after == 600.0
    assert _methods(log) == ["POST", "PUT"]


def test_a_live_308_claiming_the_whole_file_sends_nothing_more(cut, tmp_path):
    """Every byte received but no video: not a state to continue from (the next request
    would carry a reversed range). The session is probed later."""
    from video_grouper.utils.youtube_upload import CHUNK_UNIT

    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (3 * CHUNK_UNIT))
    log: list = []
    up = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "308", "range": f"bytes=0-{3 * CHUNK_UNIT - 1}"}, b""),
            ({"status": "200"}, b'{"id": "YTNEVER0001"}'),
        ],
        log,
    )
    with pytest.raises(UploadSessionUnknownError):
        _upload(up, str(big), chunk_size=CHUNK_UNIT, strict=True)
    assert _methods(log) == ["POST", "PUT"]


# ---------------------------------------------------------------------------
# Quota on every phase; a bounded scan; smoke mode
# ---------------------------------------------------------------------------


def test_quota_spent_when_reading_the_channel_is_quota():
    from video_grouper.utils.youtube_upload import YouTubeQuotaError

    quota = b'{"error": {"errors": [{"reason": "quotaExceeded"}]}}'
    up = _uploader([({"status": "403"}, quota)], [])
    with pytest.raises(YouTubeQuotaError):
        up.channel_id()


def test_a_search_never_reads_more_than_its_share_of_the_quota(cut, monkeypatch):
    """A channel with more uploads since the reel was made than a search covers: it stops at
    its page budget (split across its scans) instead of spending the day's quota and starting
    over every day."""
    from datetime import UTC, datetime

    from video_grouper.utils import youtube_upload as yu

    monkeypatch.setattr(yu, "SCAN_PAGE_BUDGET", 6)
    log: list = []
    responses = [_channel(), *_pages(3), _channel(), *_pages(3)]
    up = _uploader(responses, log)
    since = datetime(2026, 12, 1, tzinfo=UTC)  # every page is newer: no floor reached
    with patch("video_grouper.utils.youtube_upload.time.sleep"):
        assert up.adopt_marked_upload(MARK, set(), since, waits=(1.0,)) is None
    lists = [uri for method, uri, _ in log if "playlistItems" in uri]
    assert len(lists) == 6  # 3 pages per scan, 2 scans


def test_smoke_mode_never_asks_youtube_for_the_channel():
    up = YouTubeUploader.__new__(YouTubeUploader)
    up.skip_upload = True
    up.youtube = None
    up.authenticate = lambda: (_ for _ in ()).throw(AssertionError("signed in"))
    assert up.channel_id() == "smoke-channel"
    assert up.find_marked_uploads(MARK, None) == []


# ---------------------------------------------------------------------------
# A request's other cuts: their sessions and tags
# ---------------------------------------------------------------------------


def test_a_finished_session_of_another_cut_of_the_request_is_used(cut):
    log: list = []
    fenced: list[int] = []
    up = _uploader([({"status": "200"}, b'{"id": "YTOTHERCUT1"}')], log)
    assert (
        _upload(
            up,
            cut,
            marker=MARK,
            other_sessions=(("https://upload.example/session-0", 300),),
            before_chunk=fenced.append,
        )
        == "YTOTHERCUT1"
    )
    assert _methods(log) == ["PUT"]  # the status query; no scan, no new upload
    assert fenced == [0]


def test_an_upload_tagged_for_another_cut_of_the_request_is_used(cut):
    other = MARK[:-1] + "0"
    log: list = []
    up = _uploader(
        [
            _channel(),
            _uploads("YTOTHER0001"),
            _videos(("YTOTHER0001", [other], "processed")),
        ],
        log,
    )
    assert _upload(up, cut, marker=MARK, other_markers=(other,)) == "YTOTHER0001"
    assert "POST" not in _methods(log)


def test_httplib2_never_sends_a_session_put_twice():
    """httplib2's reconnect retry sends a request again after a malformed answer: on the upload
    session that would be a PUT with no fence before it. The session's transport sends it once
    and raises; the session is probed later, through the fence."""
    import http.client

    import google_auth_httplib2
    import httplib2
    from google.oauth2.credentials import Credentials

    from video_grouper.utils.youtube_upload import _OneTryHttp, _without_auth_replay

    class _Conn:
        sock = object()
        sent = 0

        def connect(self):
            pass

        def close(self):
            pass

        def request(self, *_a, **_kw):
            _Conn.sent += 1

        def getresponse(self):
            raise http.client.BadStatusLine("garbled")

    original = httplib2.Http(timeout=17)
    original.connections["https:upload.example"] = object()  # a socket the client holds
    authed = google_auth_httplib2.AuthorizedHttp(Credentials(token="t"), http=original)
    session = _without_auth_replay(authed)
    assert isinstance(session.http, _OneTryHttp)
    assert session.http.follow_redirects is False
    # Its own connection pool: an upload never shares a socket with the client's other calls.
    assert session.http.connections == {}
    assert "https:upload.example" in original.connections
    assert session.http.timeout == 17
    with pytest.raises(http.client.BadStatusLine):
        session.http._conn_request(_Conn(), "/upload", "PUT", b"x", {})
    assert _Conn.sent == 1

    # What it guards against: httplib2 itself sends the PUT again.
    _Conn.sent = 0
    with pytest.raises(http.client.BadStatusLine):
        httplib2.Http()._conn_request(_Conn(), "/upload", "PUT", b"x", {})
    assert _Conn.sent == 2
