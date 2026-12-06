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
# Round 4: a scan answers only once it reached its floor; unknown is never "present"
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
    """No time to stop at: it reads to the end, however long, rather than stop at a page cap
    and call the upload absent."""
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


def test_an_adaptive_upload_starts_small_and_grows_with_the_line(cut, tmp_path):
    from video_grouper.utils.youtube_upload import CHUNK_UNIT

    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (6 * CHUNK_UNIT))
    log: list = []
    sizes: list[int] = []
    up = _uploader(
        [
            ({"status": "200", "location": SESSION}, b""),
            ({"status": "308", "range": f"bytes=0-{4 * CHUNK_UNIT - 1}"}, b""),
            ({"status": "200"}, b'{"id": "YTGROW01"}'),
        ],
        log,
    )
    assert (
        _upload(up, str(big), chunk_size=8 * CHUNK_UNIT, chunk_seconds=120.0)
        == "YTGROW01"
    )
    for method, _uri, headers in log:
        if method == "PUT":
            first, last = headers["Content-Range"].split()[1].split("/")[0].split("-")
            sizes.append(int(last) - int(first) + 1)
    assert sizes[0] == 4 * CHUNK_UNIT  # 1 MiB first, before the rate is known
    assert sizes[1] == 2 * CHUNK_UNIT  # then the rest, in one bigger chunk


# ---------------------------------------------------------------------------
# Round 5: every PUT is fenced; quota and answers without a video are unknown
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
    assert resumed == [50]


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
