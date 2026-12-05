"""Fixtures for TTT integration tests.

Overrides root conftest autouse fixtures so real HTTP and filesystem work.
Provides session-scoped authenticated TTTApiClient and Supabase admin client.

Required environment variables (or defaults for local Supabase):
  TTT_API_URL          - TTT backend URL (default: http://localhost:8000)
  TTT_SUPABASE_URL     - Supabase auth URL (default: http://localhost:54321)
  TTT_SUPABASE_ANON_KEY - Supabase anon/publishable key
  TTT_SUPABASE_SERVICE_KEY - Supabase service role key (for admin cleanup)
  TTT_TEST_EMAIL       - Test user email (default: mark.blakley@gmail.com)
  TTT_TEST_PASSWORD    - Test user password (default: password123)
  TTT_SYNC_CHECK_IN_URL - the check-in address TTT hands out at sign-in
                          (``sync.check_in_url``, ``{TTT_SUPABASE_URL}/rest/v1/rpc/device_sync``
                          locally); check-in tests skip without it
  TTT_DATABASE_URL     - the local TTT database (default: postgresql://postgres:postgres@
                          localhost:54322/postgres), for test-only setup the API does not offer
                          a non-admin (a team's Premium grant); tests that need it skip without it
"""

import os
import time
import uuid
from typing import Any

import httpx
import pytest

from video_grouper.api_integrations.ttt_api import TTTApiClient

# ---------------------------------------------------------------------------
# Local TTT environment constants (from env vars or local defaults)
# ---------------------------------------------------------------------------
TTT_API_URL = os.environ.get("TTT_API_URL", "http://localhost:8000")
SUPABASE_URL = os.environ.get("TTT_SUPABASE_URL", "http://localhost:54321")
SUPABASE_ANON_KEY = os.environ.get("TTT_SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_KEY = os.environ.get("TTT_SUPABASE_SERVICE_KEY", "")
TEST_EMAIL = os.environ.get("TTT_TEST_EMAIL", "mark.blakley@gmail.com")
TEST_PASSWORD = os.environ.get("TTT_TEST_PASSWORD", "password123")
SYNC_CHECK_IN_URL = os.environ.get("TTT_SYNC_CHECK_IN_URL", "")
DATABASE_URL = os.environ.get(
    "TTT_DATABASE_URL", "postgresql://postgres:postgres@localhost:54322/postgres"
)

# Seed data UUIDs (from supabase/seed/*.sql)
TEAM_ID = "80000000-0000-0000-0000-000000000001"
CAMERA_ID = "c0000000-0000-0000-0000-000000000001"
CAMERA_MANAGER_ID = "e0000000-0000-0000-0007-000000000001"
GAME_SESSION_ID = "e0000000-0000-0000-0006-000000000001"
PENDING_CLIP_REQUEST_ID = "e0000000-0000-0000-0008-000000000001"
PENDING_PROCESSING_JOB_ID = "e0000000-0000-0000-000b-000000000001"
SERVICE_INSTANCE_ID = "e0000000-0000-0000-000a-000000000001"
MOMENT_TAG_1_ID = "e0000000-0000-0000-000c-000000000001"
MOMENT_TAG_2_ID = "e0000000-0000-0000-000c-000000000002"
USER_ID = "31170262-cbec-460a-a017-94d3ff2c3e9e"
SEED_RECORDING_ID = "d0000000-0000-0000-0000-000000000003"  # pending recording


# ---------------------------------------------------------------------------
# Override root conftest autouse fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def mock_file_system():
    """Override: use real filesystem for TTT integration tests."""
    yield {}


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """Override: no av.open mocking."""
    yield None


@pytest.fixture(autouse=True)
def mock_httpx():
    """Override: use real httpx."""
    yield None


# ---------------------------------------------------------------------------
# TTT backend fixtures (session-scoped)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def ttt_backend_available():
    """Check if TTT backend is running and keys are configured; skip if not."""
    if not SUPABASE_ANON_KEY:
        pytest.skip("TTT_SUPABASE_ANON_KEY not set")
    try:
        resp = httpx.get(f"{TTT_API_URL}/health", timeout=10.0)
        if resp.status_code >= 500:
            pytest.skip("TTT backend unhealthy")
    except Exception as exc:
        pytest.skip(f"TTT backend not available at {TTT_API_URL}: {exc}")


def seed_session(client: TTTApiClient) -> None:
    """Give ``client`` a session for the seeded test user.

    Soccer-cam signs in through TTT's browser flow (/api/device-auth), which a
    test can't click through; the harness gets a session from the local auth
    server directly instead. Test-only: soccer-cam itself never does this.
    """
    resp = httpx.post(
        f"{SUPABASE_URL}/auth/v1/token?grant_type=password",
        headers={"apikey": SUPABASE_ANON_KEY},
        json={"email": TEST_EMAIL, "password": TEST_PASSWORD},
        timeout=30,
    )
    resp.raise_for_status()
    session = resp.json()
    # What TTT's device sign-in hands out with the session. The renewal address
    # is the auth server's own token endpoint, the one used just above.
    session["sync"] = {
        "check_in_url": SYNC_CHECK_IN_URL or f"{TTT_API_URL}/check-in-not-configured",
        "token_url": f"{SUPABASE_URL}/auth/v1/token?grant_type=refresh_token",
        "api_key": SUPABASE_ANON_KEY,
    }
    client._store_auth_response(session)


@pytest.fixture(scope="session")
def ttt_client(ttt_backend_available, tmp_path_factory):
    """Session-scoped authenticated TTTApiClient for live TTT tests."""
    storage = str(tmp_path_factory.mktemp("ttt_integration"))
    client = TTTApiClient(
        api_base_url=TTT_API_URL,
        storage_path=storage,
    )
    seed_session(client)
    yield client
    client._http.close()


@pytest.fixture(scope="session")
def supabase_admin(ttt_backend_available):
    """Admin client for PostgREST -- creates/deletes test data directly.

    Uses the Supabase service role key which bypasses RLS.
    Tables are in the coaching_sessions schema.
    """
    client = httpx.Client(
        base_url=f"{SUPABASE_URL}/rest/v1",
        headers={
            "apikey": SUPABASE_SERVICE_KEY,
            "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
            "Accept-Profile": "coaching_sessions",
            "Content-Profile": "coaching_sessions",
        },
        timeout=10.0,
    )
    yield client
    client.close()


def supabase_delete(admin_client: httpx.Client, table: str, record_id: str):
    """Best-effort delete a record via PostgREST. Logs but doesn't raise."""
    try:
        admin_client.delete(f"/{table}?id=eq.{record_id}")
    except Exception:
        pass  # Cleanup failure is not a test failure


# ---------------------------------------------------------------------------
# Check-in and Premium helpers
# ---------------------------------------------------------------------------


def check_in_now(client: TTTApiClient, body: dict[str, Any]) -> dict[str, Any]:
    """A check-in that is not throttled.

    TTT accepts one check-in per machine every 15 seconds and answers a sooner
    one with ``{throttled: true, retry_after_seconds}`` (registering the machine
    counts as contact). Soccer-cam waits that long; so does this helper, once,
    so a test asserts on a real check-in rather than on the throttle.
    """
    reply = client.check_in(body)
    if reply.get("throttled"):
        wait = float(reply.get("retry_after_seconds") or 0)
        assert 0 < wait <= 60, f"unexpected retry_after_seconds: {wait}"
        time.sleep(wait + 1)
        reply = client.check_in(body)
    assert not reply.get("throttled"), "throttled again after the advertised wait"
    return reply


@pytest.fixture
def premium_team(ttt_backend_available):
    """The seed team holds Premium for the length of the test.

    A team's Premium grant is made by a platform admin, and a platform admin
    also skips every Premium check, so granting it through the API would not
    test a Premium team. The grant goes straight into the local database (the
    way TTT's own E2E links a Drive account) and is revoked afterwards if this
    fixture made it.
    """
    psycopg2 = pytest.importorskip("psycopg2")
    try:
        conn = psycopg2.connect(DATABASE_URL, connect_timeout=5)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"TTT database not reachable at TTT_DATABASE_URL: {exc}")
    conn.autocommit = True
    grant_id = str(uuid.uuid4())
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO core.entitlement_grants "
                "(id, entitlement_key, team_id, granted_by, granted_at, notes, source_ref) "
                "VALUES (%s, 'premium', %s, %s, now(), %s, %s) "
                "ON CONFLICT DO NOTHING RETURNING id",
                (
                    grant_id,
                    TEAM_ID,
                    USER_ID,
                    "soccer-cam integration test",
                    "test:soccer-cam-integration",
                ),
            )
            made = cur.fetchone() is not None
        yield TEAM_ID
    finally:
        try:
            if "made" in locals() and made:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE core.entitlement_grants SET revoked_at = now() "
                        "WHERE id = %s",
                        (grant_id,),
                    )
        finally:
            conn.close()
