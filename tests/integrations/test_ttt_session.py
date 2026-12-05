"""TTTApiClient.ensure_signed_in: the one session gate every TTT port uses.

An expired access token with a refresh token still held is a session, not
"signed out": the gate refreshes it. It never raises, backs off after a failed
refresh (offline at the field), and refreshes once however many threads ask.
"""

import threading
import time

import httpx
import pytest

import video_grouper.api_integrations.ttt_api as ttt_api
from tests.integrations.expired_ttt import ExpiredTTTSession, make_jwt


def test_a_valid_token_is_signed_in_without_any_request(expired_ttt):
    expired_ttt.client._access_token = make_jwt(time.time() + 3600)
    expired_ttt.client._expires_at = time.time() + 3600
    assert expired_ttt.client.ensure_signed_in() is True
    assert expired_ttt.requests == []


def test_an_expired_token_is_refreshed(expired_ttt):
    client = expired_ttt.client
    assert client.is_authenticated() is False
    assert client.ensure_signed_in() is True
    assert expired_ttt.refreshes == 1
    assert client.is_authenticated() is True
    assert client._refresh_token_value == "refresh-2"
    assert client.ensure_signed_in() is True  # fresh now: no second refresh
    assert expired_ttt.refreshes == 1


def test_an_expired_token_is_renewed_at_the_sessions_token_address(expired_ttt):
    """Renewal goes to the address the sign-in handed out, with its key; never
    to TTT's API."""
    assert expired_ttt.client.ensure_signed_in() is True
    assert expired_ttt.renewals == [("public-key", "refresh-1")]
    assert not [r for r in expired_ttt.requests if r.url.host == "ttt.example"]
    # A renewal's reply carries no sync addresses: the sign-in's are kept.
    assert expired_ttt.client.has_sync() is True


def test_a_failed_refresh_backs_off_then_retries(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(ttt_api.time, "monotonic", lambda: clock[0])
    session = ExpiredTTTSession(str(tmp_path), refresh_ok=False)
    client = session.client

    assert client.ensure_signed_in() is False
    assert session.refreshes == 1
    clock[0] += client.REFRESH_BACKOFF_SECONDS - 1
    assert client.ensure_signed_in() is False
    assert session.refreshes == 1  # still backing off: no request

    clock[0] += 2
    session.refresh_ok = True
    assert client.ensure_signed_in() is True
    assert session.refreshes == 2


def test_the_refresh_backoff_doubles_up_to_ten_minutes(tmp_path, monkeypatch):
    """Offline for long (at the field), the wait doubles from 60 s to 600 s
    instead of a renewal attempt every minute for good."""
    clock = [1000.0]
    monkeypatch.setattr(ttt_api.time, "monotonic", lambda: clock[0])
    session = ExpiredTTTSession(str(tmp_path), refresh_ok=False)
    client = session.client

    waits = []
    for _ in range(6):
        before = session.refreshes
        assert client.ensure_signed_in() is False
        assert session.refreshes == before + 1
        wait = client._refresh_retry_at - clock[0]
        waits.append(wait)
        clock[0] += wait - 1
        assert client.ensure_signed_in() is False
        assert session.refreshes == before + 1  # still waiting
        clock[0] += 1
    assert waits == [60, 120, 240, 480, 600, 600]

    session.refresh_ok = True
    assert client.ensure_signed_in() is True
    assert client._refresh_failures == 0  # a renewal ends the backoff


def test_api_calls_share_the_growing_backoff(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(ttt_api.time, "monotonic", lambda: clock[0])
    session = ExpiredTTTSession(str(tmp_path), refresh_ok=False)
    client = session.client
    assert client.ensure_signed_in() is False
    clock[0] += 60
    with pytest.raises(ttt_api.TTTApiError):
        client.get_team_assignments()  # the second failure
    assert client._refresh_retry_at - clock[0] == 120


def test_a_dead_refresh_token_signs_out(tmp_path):
    session = ExpiredTTTSession(str(tmp_path))

    def refused(request):
        session.requests.append(request)
        return httpx.Response(
            400,
            json={
                "code": 400,
                "error_code": "refresh_token_not_found",
                "msg": "Invalid Refresh Token: Refresh Token Not Found",
            },
        )

    session.client._http = httpx.Client(transport=httpx.MockTransport(refused))
    assert session.client.ensure_signed_in() is False
    assert session.client.has_session() is False


def test_a_session_saved_without_sync_addresses_asks_for_a_new_sign_in(tmp_path):
    """A session saved before sign-in handed out where to renew it can't be
    renewed: once its access token runs out it is signed out, with no
    request, so the dashboard asks for a sign-in."""
    session = ExpiredTTTSession(str(tmp_path))
    session.client._sync = None
    assert session.client.ensure_signed_in() is False
    assert session.client.has_session() is False
    assert session.requests == []


def test_offline_never_raises(tmp_path):
    session = ExpiredTTTSession(str(tmp_path))

    def offline(request):
        raise httpx.ConnectError("no route to host", request=request)

    session.client._http = httpx.Client(transport=httpx.MockTransport(offline))
    assert session.client.ensure_signed_in() is False


def test_no_refresh_token_means_signed_out_without_a_request(expired_ttt):
    expired_ttt.client._refresh_token_value = None
    assert expired_ttt.client.ensure_signed_in() is False
    assert expired_ttt.client.has_session() is False
    assert expired_ttt.requests == []


def test_no_session_at_all(expired_ttt):
    client = expired_ttt.client
    client._access_token = client._refresh_token_value = client._expires_at = None
    assert client.ensure_signed_in() is False
    assert client.has_session() is False
    assert expired_ttt.requests == []


def test_a_session_without_a_refresh_token_cannot_renew(expired_ttt):
    client = expired_ttt.client
    # A session with no refresh token to renew it with.
    client._store_auth_response(
        {
            "access_token": make_jwt(time.time() + 3600),
            "refresh_token": "",
            "expires_in": 3600,
        }
    )
    assert client.ensure_signed_in() is True
    # Expired: nothing to refresh with -> signed out, no request made.
    client._expires_at = time.time() - 1
    assert client.ensure_signed_in() is False
    assert expired_ttt.requests == []


def test_a_new_sign_in_ends_the_backoff(tmp_path):
    session = ExpiredTTTSession(str(tmp_path), refresh_ok=False)
    client = session.client
    assert client.ensure_signed_in() is False
    # A session with no refresh token to renew it with.
    client._store_auth_response(
        {
            "access_token": make_jwt(time.time() + 3600),
            "refresh_token": "",
            "expires_in": 3600,
        }
    )
    assert client._refresh_retry_at == 0.0
    assert client.ensure_signed_in() is True


def test_has_session_counts_a_refreshable_expired_token(expired_ttt):
    assert expired_ttt.client.is_authenticated() is False
    assert expired_ttt.client.has_session() is True


def test_concurrent_callers_refresh_once(expired_ttt):
    client = expired_ttt.client
    results: list[bool] = []
    start = threading.Barrier(8)

    def call():
        start.wait()
        results.append(client.ensure_signed_in())

    threads = [threading.Thread(target=call) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [True] * 8
    assert expired_ttt.refreshes == 1  # a refresh token is spent once


def test_requests_and_the_gate_share_one_refresh(expired_ttt):
    """``_request`` refreshes under the same lock, so a port's call right after
    the gate doesn't refresh again."""
    expired_ttt.routes[("GET", "/api/device-link/me")] = []
    assert expired_ttt.client.ensure_signed_in() is True
    assert expired_ttt.client.get_team_assignments() == []
    assert expired_ttt.refreshes == 1
