"""TTTWorkSource on its own: every verb x kind maps onto the right TTT client
call with the right arguments; listing isolates kinds and is silent while
signed out; every other verb lets client errors through, as the processors
saw them before the port."""

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from video_grouper.api_integrations.ttt_api import TTTApiClient, TTTApiError
from video_grouper.integrations.registry import IntegrationContext
from video_grouper.integrations.work import (
    CLIP,
    HIGHLIGHT_REEL,
    KINDS,
    PROCESS_RECORDING,
    REPROCESS,
    WorkItem,
)
from video_grouper.integrations.work.sources.ttt import TTTWorkSource

_LISTS = {
    CLIP: "get_pending_clip_requests",
    HIGHLIGHT_REEL: "get_pending_highlights",
    PROCESS_RECORDING: "get_pending_jobs",
    REPROCESS: "get_reprocess_queue",
}


def _client(signed_in=True):
    c = MagicMock()
    c.ensure_signed_in.return_value = signed_in
    for method in _LISTS.values():
        getattr(c, method).return_value = []
    c.get_recorded_clip_requests.return_value = []
    c.claim_highlight.return_value = {"id": "w-1", "claim_id": "claim-0"}
    return c


def _source(client=None, camera_id="cam-xyz"):
    client = client or _client()
    return TTTWorkSource(client, SimpleNamespace(camera_id=camera_id)), client


def _item(kind, payload=None, status="pending", item_id="w-1"):
    return WorkItem(kind, item_id, {"id": item_id, **(payload or {})}, status)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_chosen_only_when_ttt_enabled():
    off = IntegrationContext(SimpleNamespace(ttt=SimpleNamespace(enabled=False)), ".")
    assert TTTWorkSource.from_context(off) is None

    client = _client()
    on = IntegrationContext(
        SimpleNamespace(ttt=SimpleNamespace(enabled=True, camera_id="c")),
        ".",
        {"ttt": client},
    )
    source = TTTWorkSource.from_context(on)
    assert isinstance(source, TTTWorkSource)
    assert source._client is client  # the one shared session


# ---------------------------------------------------------------------------
# pending
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pending_lists_every_kind_as_work_items():
    source, client = _source()
    client.get_pending_clip_requests.return_value = [{"id": "c1"}, {"no": "id"}]
    client.get_pending_highlights.return_value = [{"id": "r1", "source": "manual"}]
    client.get_pending_jobs.return_value = [{"id": "j1"}]
    client.get_reprocess_queue.return_value = [
        {"id": "p1", "status": "pending"},
        {"id": "p2", "status": "running", "cancel_requested": True},
        {"id": "p3"},
    ]

    items = await source.pending()

    assert [(i.kind, i.id, i.status) for i in items] == [
        (CLIP, "c1", "pending"),
        (HIGHLIGHT_REEL, "r1", "pending"),
        (PROCESS_RECORDING, "j1", "pending"),
        (REPROCESS, "p1", "pending"),
        (REPROCESS, "p2", "running"),
        (REPROCESS, "p3", ""),
    ]
    assert items[1].payload == {"id": "r1", "source": "manual"}
    assert items[4].payload["cancel_requested"] is True


@pytest.mark.asyncio
async def test_pending_asks_only_for_the_requested_kinds():
    source, client = _source()
    await source.pending([CLIP, REPROCESS])
    client.get_pending_clip_requests.assert_called_once_with()
    client.get_reprocess_queue.assert_called_once_with(None)
    client.get_pending_highlights.assert_not_called()
    client.get_pending_jobs.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("camera_id, sent", [("cam-xyz", "cam-xyz"), ("", None)])
async def test_pending_reels_are_scoped_to_this_camera(camera_id, sent):
    source, client = _source(camera_id=camera_id)
    await source.pending([HIGHLIGHT_REEL])
    client.get_pending_highlights.assert_called_once_with(
        sent, None, include_claimed=True
    )


@pytest.mark.asyncio
async def test_nothing_is_listed_while_signed_out():
    source, client = _source(_client(signed_in=False))
    assert await source.pending() == []
    for method in _LISTS.values():
        getattr(client, method).assert_not_called()


@pytest.mark.asyncio
async def test_pending_treats_an_auth_check_error_as_signed_out():
    client = _client()
    client.ensure_signed_in.side_effect = RuntimeError("token file unreadable")
    source, _ = _source(client)
    assert await source.pending() == []
    client.get_pending_clip_requests.assert_not_called()


@pytest.mark.asyncio
async def test_one_failing_kind_does_not_hide_the_others(caplog):
    source, client = _source()
    client.get_pending_clip_requests.side_effect = RuntimeError("kaboom")
    client.get_pending_highlights.return_value = [{"id": "r1"}]
    client.get_pending_jobs.return_value = None  # 204

    with caplog.at_level(logging.ERROR):
        items = await source.pending()

    assert [(i.kind, i.id) for i in items] == [(HIGHLIGHT_REEL, "r1")]
    assert any("clip" in r.message and r.exc_info for r in caplog.records)


@pytest.mark.asyncio
async def test_reprocess_queue_failure_is_quiet(caplog):
    # 403 = "not a camera-manager for any team": logged at debug only.
    source, client = _source()
    client.get_reprocess_queue.side_effect = TTTApiError("403", status_code=403)
    with caplog.at_level(logging.DEBUG):
        assert await source.pending([REPROCESS]) == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("reprocess: queue poll refused" in r.message for r in caplog.records)
    # An answer, not a failure: nothing to ask again about.
    assert source.last_pending_complete is True


@pytest.mark.asyncio
async def test_a_kind_that_fails_to_list_marks_the_listing_incomplete():
    source, client = _source()
    client.get_pending_clip_requests.side_effect = TTTApiError("down", status_code=503)
    client.get_reprocess_queue.return_value = []
    assert await source.pending([CLIP, REPROCESS]) == []
    assert source.last_pending_complete is False

    client.get_pending_clip_requests.side_effect = None
    client.get_pending_clip_requests.return_value = []
    await source.pending([CLIP, REPROCESS])
    assert source.last_pending_complete is True


@pytest.mark.asyncio
async def test_signed_out_listing_is_incomplete():
    source, client = _source()
    client.ensure_signed_in.return_value = False
    assert await source.pending([CLIP]) == []
    assert source.last_pending_complete is False


@pytest.mark.asyncio
async def test_pending_lets_cancellation_through():
    source, client = _source()
    client.get_pending_clip_requests.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await source.pending([CLIP])


# ---------------------------------------------------------------------------
# claim
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_claim_clip_starts_the_request():
    source, client = _source()
    client.start_clip_request.return_value = None
    assert await source.claim(_item(CLIP)) == {}
    client.start_clip_request.assert_called_once_with("w-1")


@pytest.mark.asyncio
async def test_recorded_clips_poll_claim_and_complete_with_exact_scope():
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    row = {"id": "clip", "recording_source": {"recording_id": "capture"}}
    client.get_recorded_clip_requests.return_value = [row]
    client.claim_recorded_clip_request.return_value = row
    (item,) = await source.pending([CLIP])
    client.get_recorded_clip_requests.assert_called_once_with("install")
    assert await source.claim(item) == row
    client.claim_recorded_clip_request.assert_called_with("clip", "install", "capture")
    await source.complete(item, {"url": "https://example.test/clip"})
    client.fulfill_recorded_clip_request.assert_called_once_with(
        "clip", "install", "capture", "https://example.test/clip", None
    )
    client.claim_recorded_clip_request.side_effect = TTTApiError(
        "lost", status_code=409
    )
    assert await source.claim(item) is None
    client.start_clip_request.assert_not_called()
    client.fulfill_clip_request.assert_not_called()


@pytest.mark.asyncio
async def test_legacy_queue_still_works_when_the_recorded_route_is_missing():
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    client.get_pending_clip_requests.return_value = [{"id": "old"}]
    client.get_recorded_clip_requests.side_effect = TTTApiError(
        "not found", status_code=404
    )
    (item,) = await source.pending([CLIP])
    assert item.id == "old"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [TimeoutError("timed out"), json.JSONDecodeError("not JSON", "<html>", 0)],
)
async def test_legacy_work_survives_any_recorded_queue_failure(failure):
    # A timeout, or an older deployment answering the new path with an HTML page.
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    client.get_pending_clip_requests.return_value = [{"id": "old"}]
    client.get_recorded_clip_requests.side_effect = failure
    (item,) = await source.pending([CLIP])
    assert item.id == "old"


@pytest.mark.asyncio
async def test_recorded_work_survives_a_legacy_queue_failure():
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    client.get_pending_clip_requests.side_effect = TTTApiError("down", status_code=502)
    client.get_recorded_clip_requests.return_value = [
        {"id": "exact", "recording_source": {"recording_id": "capture"}}
    ]
    (item,) = await source.pending([CLIP])
    assert item.id == "exact"


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_rows", [[], [{"id": "old"}]])
async def test_one_failed_clip_queue_makes_the_listing_incomplete(legacy_rows):
    """The legacy queue answers (even with nothing), the recorded one times
    out: its work is unknown, so the listing must not count as complete, or
    the poller marks the counter seen and the recorded clip is missed."""
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    client.get_pending_clip_requests.return_value = legacy_rows
    client.get_recorded_clip_requests.side_effect = TimeoutError("timed out")
    items = await source.pending([CLIP])
    assert [i.id for i in items] == [r["id"] for r in legacy_rows]
    assert source.last_pending_complete is False

    client.get_recorded_clip_requests.side_effect = None
    client.get_recorded_clip_requests.return_value = []
    await source.pending([CLIP])
    assert source.last_pending_complete is True


@pytest.mark.asyncio
async def test_a_missing_recorded_route_is_an_answer_not_a_failure():
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    client.get_recorded_clip_requests.side_effect = TTTApiError(
        "not found", status_code=404
    )
    await source.pending([CLIP])
    assert source.last_pending_complete is True


@pytest.mark.asyncio
async def test_clip_poll_fails_only_when_every_queue_fails(caplog):
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    client.get_pending_clip_requests.side_effect = TTTApiError("down", status_code=502)
    client.get_recorded_clip_requests.side_effect = TimeoutError("timed out")
    with caplog.at_level(logging.ERROR):
        assert await source.pending([CLIP]) == []
    assert "clip poll raised" in caplog.text


@pytest.mark.asyncio
async def test_blocked_recorded_clip_hands_the_claim_back():
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    item = _item(CLIP, {"recording_source": {"recording_id": "capture"}})
    await source.blocked(item, "footage no longer verifiable")
    client.release_recorded_clip_request.assert_called_once_with(
        "w-1", "install", "capture", "footage no longer verifiable"
    )
    # Already cancelled, fulfilled or reassigned: nothing left to hand back.
    for status in (404, 409):
        client.release_recorded_clip_request.side_effect = TTTApiError(
            "gone", status_code=status
        )
        await source.blocked(item, "again")
    client.release_recorded_clip_request.side_effect = TTTApiError(
        "down", status_code=502
    )
    with pytest.raises(TTTApiError):
        await source.blocked(item, "again")


@pytest.mark.asyncio
async def test_a_retryable_problem_with_a_claimed_recording_keeps_the_claim():
    """MUST 2 (2026-12-04): a recorded request whose upload failed reports why to
    the requester through the recorded route, keeping its claim; it is not handed
    back. A claim gone meanwhile (409) is not an error; a TTT without the route
    (404/405) raises, so the report isn't taken as sent and is tried again."""
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    item = _item(CLIP, {"recording_source": {"recording_id": "capture"}})
    await source.blocked(item, "The YouTube upload failed", {"retryable": True})
    client.report_recorded_clip_delivery_error.assert_called_once_with(
        "w-1", "install", "capture", "The YouTube upload failed"
    )
    client.release_recorded_clip_request.assert_not_called()
    client.report_clip_delivery_error.assert_not_called()
    client.report_recorded_clip_delivery_error.side_effect = TTTApiError(
        "gone", status_code=409
    )
    await source.blocked(item, "again", {"retryable": True})
    for status in (404, 405, 502):
        client.report_recorded_clip_delivery_error.side_effect = TTTApiError(
            "no", status_code=status
        )
        with pytest.raises(TTTApiError):
            await source.blocked(item, "again", {"retryable": True})
    client.release_recorded_clip_request.assert_not_called()


@pytest.mark.asyncio
async def test_blocked_game_clip_reports_why_it_is_not_delivered():
    """A game-session clip request keeps its status; TTT shows the requester the reason
    (integration audit 2026-12-04, item 6). An older TTT without the route, or a request
    fulfilled or cancelled meanwhile, is not an error."""
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    item = _item(CLIP, {"game_session_id": "gs-1"})
    await source.blocked(item, "The YouTube upload failed")
    client.report_clip_delivery_error.assert_called_once_with(
        "w-1", "The YouTube upload failed"
    )
    client.release_recorded_clip_request.assert_not_called()
    for status in (404, 405, 409):
        client.report_clip_delivery_error.side_effect = TTTApiError(
            "gone", status_code=status
        )
        await source.blocked(item, "again")
    client.report_clip_delivery_error.side_effect = TTTApiError("down", status_code=502)
    with pytest.raises(TTTApiError):
        await source.blocked(item, "again")


def _refused_start(client, wording="reworded by TTT"):
    # The wording is deliberately not TTT's: the claim must not depend on it.
    client.start_clip_request.side_effect = TTTApiError(
        wording, status_code=400, response_body=json.dumps({"detail": wording})
    )


@pytest.mark.asyncio
async def test_claim_clip_already_started_is_ours_to_continue():
    source, client = _source()
    _refused_start(client)
    client.current_user_id.return_value = "me"
    client.get_clip_request.return_value = {
        "id": "w-1",
        "status": "in_progress",
        "camera_manager": {"user_id": "me"},
    }
    assert await source.claim(_item(CLIP)) == {}
    client.get_clip_request.assert_called_once_with("w-1")


@pytest.mark.asyncio
async def test_claim_clip_in_progress_for_someone_else_is_not_taken():
    """Codex review: handed to another camera manager between the refused
    start and the status read: not ours, so not cut by this install."""
    source, client = _source()
    _refused_start(client)
    client.current_user_id.return_value = "me"
    client.get_clip_request.return_value = {
        "id": "w-1",
        "status": "in_progress",
        "camera_manager": {"user_id": "someone-else"},
    }
    assert await source.claim(_item(CLIP)) is None


@pytest.mark.asyncio
async def test_claim_clip_in_progress_with_no_known_owner_fails_this_try():
    source, client = _source()
    _refused_start(client)
    client.current_user_id.return_value = "me"
    client.get_clip_request.return_value = {"id": "w-1", "status": "in_progress"}
    with pytest.raises(TTTApiError):
        await source.claim(_item(CLIP))


@pytest.mark.parametrize("status", ["cancelled", "fulfilled"])
@pytest.mark.asyncio
async def test_claim_clip_closed_after_poll_stops_processing(status):
    source, client = _source()
    _refused_start(client)
    client.get_clip_request.return_value = {"id": "w-1", "status": status}
    assert await source.claim(_item(CLIP)) is None


@pytest.mark.asyncio
async def test_claim_clip_still_pending_after_a_refused_start_fails_this_try():
    source, client = _source()
    _refused_start(client)
    client.get_clip_request.return_value = {"id": "w-1", "status": "pending"}
    with pytest.raises(TTTApiError):
        await source.claim(_item(CLIP))


@pytest.mark.asyncio
async def test_claim_clip_gone_after_a_refused_start_is_skipped():
    source, client = _source()
    _refused_start(client)
    client.get_clip_request.side_effect = TTTApiError("gone", status_code=404)
    assert await source.claim(_item(CLIP)) is None


@pytest.mark.asyncio
async def test_claim_clip_taken_by_another_manager_is_skipped(caplog):
    """TTT's 409 (another camera manager took the unassigned request) is
    skipped and logged at INFO, not raised as an error."""
    source, client = _source()
    client.start_clip_request.side_effect = TTTApiError("taken", status_code=409)
    with caplog.at_level("INFO"):
        assert await source.claim(_item(CLIP)) is None
    assert not [r for r in caplog.records if r.levelname in ("ERROR", "WARNING")]
    client.get_clip_request.assert_not_called()


@pytest.mark.asyncio
async def test_claim_clip_other_errors_propagate():
    source, client = _source()
    client.start_clip_request.side_effect = TTTApiError("boom", status_code=500)
    with pytest.raises(TTTApiError):
        await source.claim(_item(CLIP))


@pytest.mark.asyncio
@pytest.mark.parametrize("camera_id, sent", [("cam-xyz", "cam-xyz"), (None, None)])
async def test_claim_reel_sends_camera_id_and_passes_a_lost_race_through(
    camera_id, sent
):
    source, client = _source(camera_id=camera_id)
    client.claim_highlight.return_value = None  # 409
    assert await source.claim(_item(HIGHLIGHT_REEL)) is None
    client.claim_highlight.assert_called_once_with("w-1", sent, None)


@pytest.mark.asyncio
async def test_claim_job_and_reprocess():
    source, client = _source()
    client.claim_job.return_value = None
    client.claim_reprocess_request.return_value = {"id": "w-1", "kind": "restart"}

    assert await source.claim(_item(PROCESS_RECORDING)) == {}
    assert await source.claim(_item(REPROCESS)) == {"id": "w-1", "kind": "restart"}
    client.claim_job.assert_called_once_with("w-1", None)
    client.claim_reprocess_request.assert_called_once_with("w-1", None)


# ---------------------------------------------------------------------------
# details / latest
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload, called, not_called",
    [
        ({}, "get_highlight_game_clips", "get_highlight_moment_clips"),
        (
            {"source": "manual"},
            "get_highlight_game_clips",
            "get_highlight_moment_clips",
        ),
        (
            {"source": "moment_tagger"},
            "get_highlight_moment_clips",
            "get_highlight_game_clips",
        ),
    ],
)
async def test_reel_details_fetch_the_clips_for_the_reel_source(
    payload, called, not_called
):
    source, client = _source()
    getattr(client, called).return_value = [{"id": "clip-0"}]
    details = await source.details(_item(HIGHLIGHT_REEL, payload))
    assert details == {"clips": [{"id": "clip-0"}]}
    getattr(client, called).assert_called_once_with("w-1")
    getattr(client, not_called).assert_not_called()


@pytest.mark.asyncio
async def test_reprocess_details_fetch_the_recording():
    source, client = _source()
    client.get_camera_recording.return_value = {"id": "rec-1", "file_group": "g"}
    details = await source.details(_item(REPROCESS, {"recording_id": "rec-1"}))
    assert details == {"recording": {"id": "rec-1", "file_group": "g"}}
    client.get_camera_recording.assert_called_once_with("rec-1")


@pytest.mark.asyncio
async def test_reel_latest_refetches_the_reel():
    source, client = _source()
    client.get_highlight.return_value = {"id": "w-1", "youtube_video_id": "YT"}
    assert await source.latest(_item(HIGHLIGHT_REEL)) == {
        "id": "w-1",
        "youtube_video_id": "YT",
    }
    client.get_highlight.assert_called_once_with("w-1")


# ---------------------------------------------------------------------------
# progress / blocked
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_progress_per_kind():
    source, client = _source()

    await source.progress(_item(HIGHLIGHT_REEL), "trimming", 33)
    client.update_highlight_progress.assert_called_once_with(
        "w-1",
        stage="trimming",
        percent=33,
        machine_id=None,
        claim_id=None,
        upload_channel_id=None,
    )

    await source.progress(
        _item(PROCESS_RECORDING), "downloading", 0, {"message": "Starting download"}
    )
    client.update_job_progress.assert_called_once_with(
        "w-1", "downloading", {"percent": 0, "message": "Starting download"}, None
    )

    await source.progress(_item(REPROCESS, status="claimed"), "stabilize")
    client.update_reprocess_status.assert_called_once_with(
        "w-1", "running", "stabilize", None, outcome=None, machine_id=None
    )


@pytest.mark.asyncio
async def test_blocked_reel_reports_this_camera():
    source, client = _source()
    await source.blocked(_item(HIGHLIGHT_REEL), "Clip 1 source dir not found")
    client.report_blocker.assert_called_once_with(
        "w-1", "cam-xyz", "Clip 1 source dir not found"
    )


# ---------------------------------------------------------------------------
# complete / fail / cancelled
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_complete_per_kind():
    source, client = _source()

    await source.complete(_item(CLIP), {"url": "https://u", "notes": "2 clip(s)"})
    client.fulfill_clip_request.assert_called_once_with("w-1", "https://u", "2 clip(s)")

    await source.complete(
        _item(HIGHLIGHT_REEL), {"file_path": "/h/r.mp4", "youtube_video_id": "YT"}
    )
    client.complete_highlight.assert_called_once_with(
        "w-1",
        file_path="/h/r.mp4",
        youtube_video_id="YT",
        machine_id=None,
        claim_id=None,
    )

    await source.complete(_item(PROCESS_RECORDING), {"youtube_url": "https://y"})
    client.complete_job.assert_called_once_with(
        "w-1", {"youtube_url": "https://y"}, None
    )

    await source.complete(_item(REPROCESS, status="running"), {})
    client.update_reprocess_status.assert_called_once_with(
        "w-1", "completed", None, None, outcome=None, machine_id=None
    )


@pytest.mark.asyncio
async def test_fail_per_kind():
    source, client = _source()

    await source.fail(_item(HIGHLIGHT_REEL), "x" * 600)
    client.fail_highlight.assert_called_once_with("w-1", "x" * 500, None, None)

    await source.fail(_item(PROCESS_RECORDING), "Combined video not found")
    client.fail_job.assert_called_once_with("w-1", "Combined video not found", None)

    await source.fail(_item(REPROCESS, status="running"), "no local dir")
    client.update_reprocess_status.assert_called_once_with(
        "w-1", "failed", None, "no local dir", outcome=None, machine_id=None
    )


@pytest.mark.asyncio
async def test_reprocess_failed_without_a_message_sends_none():
    source, client = _source()
    await source.fail(_item(REPROCESS, status="running"), None)
    client.update_reprocess_status.assert_called_once_with(
        "w-1", "failed", None, None, outcome=None, machine_id=None
    )


@pytest.mark.asyncio
async def test_cancelled_reprocess():
    source, client = _source()
    await source.cancelled(_item(REPROCESS, status="running"))
    client.update_reprocess_status.assert_called_once_with(
        "w-1", "cancelled", None, None, outcome=None, machine_id=None
    )


# Restart requests (2026-12-05): TTT moves a request claimed ->
# running -> final, and only the install holding the footage may claim it.


@pytest.mark.asyncio
@pytest.mark.parametrize("final", ["completed", "failed", "cancelled"])
async def test_final_reprocess_status_from_claimed_goes_through_running(final):
    """claimed -> completed was refused with HTTP 400 and the request stayed
    claimed for good; a final status from claimed is sent after running."""
    client = _client()
    source = TTTWorkSource(client, machine_id="install-a")
    item = _item(REPROCESS, status="claimed")
    if final == "completed":
        await source.complete(item, {"outcome": "upload_blocked"})
    elif final == "failed":
        await source.fail(item, "boom")
    else:
        await source.cancelled(item)
    calls = client.update_reprocess_status.call_args_list
    assert [c.args[1] for c in calls] == ["running", final]
    assert all(c.kwargs["machine_id"] == "install-a" for c in calls)
    if final == "completed":
        assert calls[1].kwargs["outcome"] == "upload_blocked"


@pytest.mark.asyncio
async def test_reprocess_queue_and_claim_send_this_installs_id():
    client = _client()
    client.get_reprocess_queue.return_value = []
    client.claim_reprocess_request.return_value = {"id": "w-1"}
    source = TTTWorkSource(client, machine_id="install-a")
    await source.pending([REPROCESS])
    await source.claim(_item(REPROCESS))
    client.get_reprocess_queue.assert_called_once_with("install-a")
    client.claim_reprocess_request.assert_called_once_with("w-1", "install-a")


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [404, 409])
async def test_reprocess_claim_refused_is_not_ours(code):
    """409: the request is for the install that holds the footage (or another
    install won it); 404: gone. Neither is a failure to report."""
    client = _client()
    client.claim_reprocess_request.side_effect = TTTApiError("no", status_code=code)
    source = TTTWorkSource(client, machine_id="install-b")
    assert await source.claim(_item(REPROCESS)) is None
    client.update_reprocess_status.assert_not_called()


# ---------------------------------------------------------------------------
# What TTT can't express, and errors
# ---------------------------------------------------------------------------

_UNSUPPORTED = [
    ("details", CLIP, ()),
    ("details", PROCESS_RECORDING, ()),
    ("latest", CLIP, ()),
    ("latest", PROCESS_RECORDING, ()),
    ("latest", REPROCESS, ()),
    ("progress", CLIP, ("step",)),
    ("blocked", PROCESS_RECORDING, ("reason",)),
    ("blocked", REPROCESS, ("reason",)),
    ("fail", CLIP, ("error",)),
    ("cancelled", CLIP, ()),
    ("cancelled", HIGHLIGHT_REEL, ()),
    ("cancelled", PROCESS_RECORDING, ()),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("verb, kind, args", _UNSUPPORTED)
async def test_calls_ttt_cannot_express_raise_and_call_nothing(verb, kind, args):
    client = MagicMock(spec=TTTApiClient)
    source = TTTWorkSource(client, SimpleNamespace(camera_id="c"))
    with pytest.raises(NotImplementedError, match=verb):
        await getattr(source, verb)(_item(kind), *args)
    assert client.mock_calls == []


@pytest.mark.asyncio
async def test_unknown_kind_raises():
    source, _ = _source()
    with pytest.raises(NotImplementedError):
        await source.claim(_item("teleport"))
    assert set(KINDS) == {CLIP, HIGHLIGHT_REEL, PROCESS_RECORDING, REPROCESS}


@pytest.mark.asyncio
async def test_client_errors_propagate_from_reports():
    source, client = _source()
    client.complete_job.side_effect = TTTApiError("502", status_code=502)
    with pytest.raises(TTTApiError):
        await source.complete(_item(PROCESS_RECORDING), {})


@pytest.mark.asyncio
async def test_signed_out_reports_raise_without_any_request(tmp_path):
    """The real client refuses before touching the network when there is no
    session, so a report while signed out reaches nothing."""
    client = TTTApiClient(
        api_base_url="https://ttt.example",
        storage_path=str(tmp_path),
    )
    client._http = MagicMock()
    source = TTTWorkSource(client, SimpleNamespace(camera_id="c"))

    assert await source.pending() == []
    with pytest.raises(TTTApiError, match="Not signed in"):
        await source.claim(_item(REPROCESS))
    with pytest.raises(TTTApiError, match="Not signed in"):
        await source.complete(_item(CLIP), {"url": "u"})
    client._http.request.assert_not_called()


# ---------------------------------------------------------------------------
# An expired access token is refreshed, not read as signed out
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_expired_token_is_refreshed_and_work_is_listed(expired_ttt):
    expired_ttt.routes[("GET", "/api/internal/device-link/clip-requests")] = [
        {"id": "c1"}
    ]
    source = TTTWorkSource(expired_ttt.client, SimpleNamespace(camera_id=""))
    items = await source.pending([CLIP])
    assert [(i.kind, i.id) for i in items] == [(CLIP, "c1")]
    assert expired_ttt.refreshes == 1


# ---------------------------------------------------------------------------
# Self-registered camera ids (shared TTTCameraIds, as the device link fills it)
# ---------------------------------------------------------------------------


def _registered(*pairs, configured=None):
    from video_grouper.integrations.ttt_cameras import TTTCameraIds

    cameras = TTTCameraIds(None, configured)
    cameras.update(dict(pairs))
    return cameras


def _self_registered_source(cameras):
    client = _client()
    # empty [TTT] camera_id: the ids come from self-registration only
    return TTTWorkSource(client, SimpleNamespace(camera_id=""), cameras), client


def test_from_context_shares_the_installs_camera_ids():
    client = _client()
    ctx = IntegrationContext(
        SimpleNamespace(ttt=SimpleNamespace(enabled=True, camera_id="")),
        ".",
        {"ttt": client},
    )
    source = TTTWorkSource.from_context(ctx)
    assert source._cameras is ctx.ttt_cameras()


@pytest.mark.asyncio
async def test_pending_reels_ask_once_per_registered_camera_and_dedupe():
    source, client = _self_registered_source(
        _registered(("front", "c-1"), ("back", "c-2"))
    )
    client.get_pending_highlights.side_effect = lambda cam, machine, **_: {
        "c-1": [{"id": "r1"}, {"id": "r2"}],
        "c-2": [{"id": "r2"}, {"id": "r3"}],
    }[cam]
    items = await source.pending([HIGHLIGHT_REEL])
    assert [i.id for i in items] == ["r1", "r2", "r3"]
    assert sorted(c.args for c in client.get_pending_highlights.call_args_list) == [
        ("c-1", None),
        ("c-2", None),
    ]


@pytest.mark.asyncio
async def test_claim_and_blocker_use_the_only_registered_camera():
    source, client = _self_registered_source(_registered(("front", "c-1")))
    await source.pending([HIGHLIGHT_REEL])
    client.get_pending_highlights.assert_called_once_with(
        "c-1", None, include_claimed=True
    )
    await source.claim(_item(HIGHLIGHT_REEL))
    client.claim_highlight.assert_called_once_with("w-1", "c-1", None)
    await source.blocked(_item(HIGHLIGHT_REEL), "missing")
    client.report_blocker.assert_called_once_with("w-1", "c-1", "missing")


@pytest.mark.asyncio
async def test_with_several_cameras_the_one_that_recorded_the_clips_claims():
    source, client = _self_registered_source(
        _registered(("front", "c-1"), ("back", "c-2"))
    )
    client.get_highlight_game_clips.return_value = [
        {"id": "k1", "camera_id": "someone-else"},
        {"id": "k2", "camera_id": "c-2"},
    ]
    await source.details(_item(HIGHLIGHT_REEL))
    await source.blocked(_item(HIGHLIGHT_REEL), "missing")
    client.report_blocker.assert_called_once_with("w-1", "c-2", "missing")
    await source.claim(_item(HIGHLIGHT_REEL))
    client.claim_highlight.assert_called_once_with("w-1", "c-2", None)


@pytest.mark.asyncio
async def test_with_several_cameras_and_no_clue_the_configured_id_is_used():
    source, client = _self_registered_source(
        _registered(("front", "c-1"), ("back", "c-2"), configured="typed")
    )
    client.get_highlight_game_clips.return_value = [{"id": "k1"}]  # no camera
    await source.details(_item(HIGHLIGHT_REEL))
    await source.claim(_item(HIGHLIGHT_REEL))
    client.claim_highlight.assert_called_once_with("w-1", "typed", None)


# ---------------------------------------------------------------------------
# This install's id: TTT lists and lets claim only reels whose footage it holds
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_listing_and_claiming_reels_send_this_installs_id():
    client = _client()
    source = TTTWorkSource(
        client, SimpleNamespace(camera_id="cam-xyz"), machine_id="m-1"
    )
    await source.pending([HIGHLIGHT_REEL])
    client.get_pending_highlights.assert_called_once_with(
        "cam-xyz", "m-1", include_claimed=True
    )
    client.claim_highlight.return_value = {"id": "w-1", "claim_id": "claim-1"}
    await source.claim(_item(HIGHLIGHT_REEL))
    client.claim_highlight.assert_called_once_with("w-1", "cam-xyz", "m-1")


def test_the_installs_id_is_read_once_from_storage(tmp_path, monkeypatch):
    calls = []

    def fake(path):
        calls.append(path)
        return "m-stored"

    monkeypatch.setattr("video_grouper.utils.machine_id.get_or_create_machine_id", fake)
    source = TTTWorkSource(_client(), None, storage_path=str(tmp_path))
    assert source._machine() == "m-stored"
    assert source._machine() == "m-stored"
    assert calls == [str(tmp_path)]
    # Nowhere to keep an id: none is sent, and the server treats the install as before.
    assert TTTWorkSource(_client(), None)._machine() is None


@pytest.mark.asyncio
async def test_reel_reports_name_this_install():
    """TTT takes a reel's progress and result only from the install holding its claim,
    so every report names this install, as the claim does."""
    client = MagicMock()
    source = TTTWorkSource(client, machine_id="install")
    item = _item(HIGHLIGHT_REEL)
    await source.progress(item, "uploading", 50)
    await source.complete(item, {"file_path": "/h/r.mp4", "youtube_video_id": "YT"})
    await source.fail(item, "boom")
    assert client.update_highlight_progress.call_args.kwargs["machine_id"] == "install"
    assert client.complete_highlight.call_args.kwargs["machine_id"] == "install"
    assert client.fail_highlight.call_args.args[2] == "install"


@pytest.mark.asyncio
async def test_processing_jobs_name_this_install():
    """A job is for one install: the queue, the claim and every report carry
    this install's id, and a refused claim (409) is None."""
    client = _client()
    source = TTTWorkSource(client, machine_id="install")
    client.claim_job.side_effect = TTTApiError("for another install", status_code=409)

    await source.pending([PROCESS_RECORDING])
    client.get_pending_jobs.assert_called_once_with("install")
    assert await source.claim(_item(PROCESS_RECORDING)) is None
    client.claim_job.assert_called_once_with("w-1", "install")

    await source.progress(_item(PROCESS_RECORDING), "combining", 30)
    client.update_job_progress.assert_called_once_with(
        "w-1", "combining", {"percent": 30}, "install"
    )
    await source.complete(_item(PROCESS_RECORDING), {})
    client.complete_job.assert_called_once_with("w-1", {}, "install")
    await source.fail(_item(PROCESS_RECORDING), "x")
    client.fail_job.assert_called_once_with("w-1", "x", "install")


@pytest.mark.asyncio
async def test_every_reel_report_carries_the_claim_it_renders_under():
    """TTT refuses a report from a claim that ended (even this install's earlier one): the claim's
    token goes with every report, and stays for a failure report after a complete that failed."""
    source, client = _source()
    client.claim_highlight.return_value = {"id": "w-1", "claim_id": "claim-1"}
    await source.claim(_item(HIGHLIGHT_REEL))
    await source.progress(_item(HIGHLIGHT_REEL), "trimming", 10)
    assert client.update_highlight_progress.call_args.kwargs["claim_id"] == "claim-1"

    client.complete_highlight.side_effect = RuntimeError("TTT down")
    with pytest.raises(RuntimeError):
        await source.complete(
            _item(HIGHLIGHT_REEL), {"file_path": "/h/r.mp4", "youtube_video_id": "YT"}
        )
    assert client.complete_highlight.call_args.kwargs["claim_id"] == "claim-1"
    await source.fail(_item(HIGHLIGHT_REEL), "upload failed")
    assert client.fail_highlight.call_args.args[3] == "claim-1"

    # Settled: a later run claims afresh.
    await source.progress(_item(HIGHLIGHT_REEL), "trimming", 10)
    assert client.update_highlight_progress.call_args.kwargs["claim_id"] is None


@pytest.mark.asyncio
async def test_a_claim_without_a_token_renders_nothing():
    """An older TTT claims without a token. Reports from that run couldn't be told from a later
    claim's, so the claim is refused here instead of rendering unfenced."""
    source, client = _source()
    client.claim_highlight.return_value = {"id": "w-1"}
    with pytest.raises(RuntimeError, match="no claim token"):
        await source.claim(_item(HIGHLIGHT_REEL))
    await source.progress(_item(HIGHLIGHT_REEL), "trimming", 10)
    assert client.update_highlight_progress.call_args.kwargs["claim_id"] is None


@pytest.mark.asyncio
async def test_an_upload_report_names_the_channel_it_uploads_to():
    """TTT records the channel each claim uploads to, so a takeover that uploads to another
    channel is made visible to the reel's owner."""
    source, client = _source()
    await source.progress(
        _item(HIGHLIGHT_REEL), "uploading", 10, {"upload_channel_id": "UC-mine"}
    )
    assert (
        client.update_highlight_progress.call_args.kwargs["upload_channel_id"]
        == "UC-mine"
    )
