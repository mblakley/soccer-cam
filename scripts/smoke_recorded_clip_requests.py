"""Rehearse exact-recording clip requests against a local Team Tech Tools stack.

One camera-manager account runs two installs (A and B). Install A captured the
game; install B holds a different capture whose folder has the same name. The
script signs every user in through Supabase (real JWTs, no test overrides) and
drives the real soccer-cam pieces: ``TTTApiClient``, ``TTTWorkSource`` and
``ClipRequestProcessor`` with real FFmpeg extraction. Only the YouTube upload is
stubbed, so the output clip can be measured instead of published.

Checks:
1. A request for A's recording reaches install A only: B never lists it, the
   legacy queue never lists it, and B's same-named folder is never opened.
2. A's footage is retained in its archive root (moved, with the original-group
   marker), so A finds it, claims, cuts the clip with FFmpeg and delivers.
3. A second request names a recording whose footage A has discarded. A lists it,
   cannot verify the footage, never claims it, and the camera manager completes
   it by hand (``?manual=true``) instead.

Requires a disposable local TTT stack: the API (``TTT_API``), its Supabase
(``SUPABASE_URL``, ``SUPABASE_SERVICE_ROLE``, ``SUPABASE_ANON_KEY``), its
database (``DATABASE_URL``) and ffmpeg/ffprobe on PATH. Never point this at a
shared or hosted stack: it inserts users, a club, a team and a game.

    uv run python scripts/smoke_recorded_clip_requests.py
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import psycopg2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_grouper.api_integrations.ttt_api import TTTApiClient  # noqa: E402
from video_grouper.integrations.work.base import CLIP  # noqa: E402
from video_grouper.integrations.work.sources.ttt import TTTWorkSource  # noqa: E402
from video_grouper.models import MatchInfo  # noqa: E402
from video_grouper.task_processors.clip_request_processor import (  # noqa: E402
    ClipRequestProcessor,
)
from video_grouper.task_processors.tasks.archive.archive_task import (  # noqa: E402
    ARCHIVE_MARKER,
)
from video_grouper.utils.paths import get_trimmed_video_path  # noqa: E402

TTT = os.environ.get("TTT_API", "http://localhost:8010").rstrip("/")
SUPABASE = os.environ["SUPABASE_URL"].rstrip("/")
SERVICE_KEY = os.environ["SUPABASE_SERVICE_ROLE"]
ANON_KEY = os.environ["SUPABASE_ANON_KEY"]
DB = os.environ["DATABASE_URL"]
GROUP = "2026.11.28-09.30.00"
LOST_GROUP = "2026.11.29-09.30.00"
SEGMENT = (20, 32)  # seconds of a 60 s fixture


def http(
    method: str, url: str, token: str | None = None, body: Any = None, **headers
) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    for key, value in headers.items():
        req.add_header(key.replace("_", "-"), value)
    try:
        with urlopen(req, timeout=60) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else None
    except HTTPError as exc:
        raise RuntimeError(
            f"{method} {url} -> {exc.code}: {exc.read()[:300]!r}"
        ) from exc


def status_of(method: str, url: str, token: str, body: Any = None) -> int:
    try:
        http(method, url, token, body)
        return 200
    except RuntimeError as exc:
        return int(str(exc).split("-> ")[1].split(":")[0])


def sql(statement: str, params: tuple = ()) -> list[tuple]:
    with psycopg2.connect(DB) as conn, conn.cursor() as cur:
        cur.execute(statement, params)
        return cur.fetchall() if cur.description else []


def user(tag: str) -> tuple[str, str]:
    """Create a confirmed Supabase user; return (id, email)."""
    email = f"recorded-clip-{tag}-{uuid.uuid4().hex[:8]}@example.com"
    created = http(
        "POST",
        f"{SUPABASE}/auth/v1/admin/users",
        SERVICE_KEY,
        {"email": email, "password": "rehearsal-password-1", "email_confirm": True},
        apikey=SERVICE_KEY,
    )
    return created["id"], email


def sign_in(email: str) -> dict:
    return http(
        "POST",
        f"{SUPABASE}/auth/v1/token?grant_type=password",
        None,
        {"email": email, "password": "rehearsal-password-1"},
        apikey=ANON_KEY,
    )


def banner(text: str) -> None:
    print(f"\n=== {text}")


def stage(storage: Path, group: str, video: Path, recording: str, scope: dict) -> Path:
    """Lay a group out the way the pipeline leaves it, bound to one TTT capture."""
    folder = storage / group
    folder.mkdir(parents=True)
    (folder / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Flash\nopponent_team_name = Rivals\n"
        "location = home\nstart_time_offset = 00:00:00\n"
    )
    info = MatchInfo.from_file(str(folder / "match_info.ini"))
    raw = Path(
        get_trimmed_video_path(str(folder), info, str(storage), create_dir=False)
    )
    raw.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(video, raw)
    (folder / "state.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "files": {},
                "ttt_recording_id": recording,
                "ttt_recording_scope": scope,
            }
        )
    )
    return raw


class StubYouTube:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, float]] = []

    def upload_video(self, path, title, description, tags, privacy):
        self.uploads.append((path, duration(path)))
        return f"rehearsal{len(self.uploads):03d}"


def duration(path: str) -> float:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip())


class Cameras:
    """The install's camera ids, as ``TTTCameraIds`` would report them."""

    def __init__(self, camera_id: str) -> None:
        self._id = camera_id

    def all_ids(self) -> dict[str, str]:
        return {"main": self._id}

    def id_for(self, _name: Any) -> str:
        return self._id


def install(
    storage: Path, archive: Path, token: dict, machine: str, camera: str
) -> tuple[TTTWorkSource, ClipRequestProcessor, StubYouTube]:
    client = TTTApiClient(api_base_url=TTT, storage_path=str(storage))
    client._store_auth_response(
        {
            "access_token": token["access_token"],
            "refresh_token": token["refresh_token"],
            "expires_in": token["expires_in"],
        }
    )
    work = TTTWorkSource(
        client, storage_path=str(storage), machine_id=machine, cameras=Cameras(camera)
    )
    youtube = StubYouTube()
    config = SimpleNamespace(
        archive=SimpleNamespace(path=str(archive)),
        teams={},
        ttt=SimpleNamespace(api_base_url=TTT),
        youtube=SimpleNamespace(quota_retry_minutes=30),
    )
    processor = ClipRequestProcessor(
        storage_path=str(storage), config=config, work=work, youtube_uploader=youtube
    )
    return work, processor, youtube


async def clip_items(work: TTTWorkSource) -> dict[str, dict]:
    return {item.id: item.payload for item in await work.pending([CLIP])}


async def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="recorded-clip-rehearsal-"))
    try:
        return await rehearse(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


async def rehearse(root: Path) -> int:
    banner("1. Users, club, team and game")
    requester, requester_email = user("requester")
    manager, manager_email = user("manager")
    club, team, rival, game = (str(uuid.uuid4()) for _ in range(4))
    sql("INSERT INTO core.clubs (id, name) VALUES (%s, 'Rehearsal club')", (club,))
    for tid, name in ((team, "Rehearsal Flash"), (rival, "Rehearsal Rivals")):
        sql(
            "INSERT INTO core.teams (id, club_id, name) VALUES (%s, %s, %s)",
            (tid, club, name),
        )
    for uid in (requester, manager):
        sql(
            "INSERT INTO core.team_members (id, team_id, user_id, roles, status) "
            "VALUES (%s, %s, %s, ARRAY['member'], 'approved')",
            (str(uuid.uuid4()), team, uid),
        )
    sql(
        "INSERT INTO cameras.camera_managers (team_id, user_id, email, name) "
        "VALUES (%s, %s, %s, 'Volunteer')",
        (team, manager, manager_email),
    )
    sql(
        "INSERT INTO games.games (id, home_team_id, away_team_id, date, start_time, game_type, "
        "location) VALUES (%s, %s, %s, '2026-11-28', '2026-11-28T14:30:00Z', 'league', "
        "'North Field')",
        (game, team, rival),
    )
    manager_jwt = sign_in(manager_email)
    requester_jwt = sign_in(requester_email)["access_token"]
    cm = manager_jwt["access_token"]

    banner("2. Two installs on one camera-manager account, both registering captures")
    install_a, install_b = str(uuid.uuid4()), str(uuid.uuid4())
    for machine, name in ((install_a, "Field laptop"), (install_b, "Home desktop")):
        http(
            "POST",
            f"{TTT}/api/internal/device-link/machines/register",
            cm,
            {"machine_id": machine, "machine_name": name},
        )
    camera_a = http(
        "POST", f"{TTT}/api/cameras", cm, {"team_id": team, "name": "Sideline"}
    )
    camera_b = http(
        "POST", f"{TTT}/api/cameras", cm, {"team_id": team, "name": "Endline"}
    )

    def register(camera: dict, machine: str, group: str) -> str:
        [row] = http(
            "POST",
            f"{TTT}/api/internal/device-link/recordings?camera_id={camera['id']}"
            f"&team_id={team}&machine_id={machine}",
            cm,
            [
                {
                    "file_name": "combined.mp4",
                    "file_group": group,
                    "recording_start": f"{group[:10].replace('.', '-')}T14:30:00Z",
                }
            ],
        )
        return row["id"]

    rec = register(camera_a, install_a, GROUP)
    twin = register(camera_b, install_b, GROUP)  # the conflicting folder name
    lost = register(camera_a, install_a, LOST_GROUP)
    for recording, group, video in (
        (rec, GROUP, "fieldkeptA1"),
        (lost, LOST_GROUP, "fieldlostB2"),
    ):
        http(
            "POST",
            f"{TTT}/api/internal/device-link/auto-match-video",
            cm,
            {
                "team_id": team,
                "game_id": game,
                "recording_id": recording,
                "recording_group_dir": group,
                "recorded_at": "2026-11-28T14:30:00Z",
                "full_field_video_url": f"https://youtu.be/{video}",
            },
        )
    listed = http(
        "GET",
        f"{TTT}/api/clip-requests/recordings?team_id={team}&game_id={game}",
        requester_jwt,
    )
    assert {r["recording_id"] for r in listed} == {rec, lost}, listed
    print(f"  published recordings offered to the requester: {len(listed)}")

    banner(
        "3. Footage on disk: A retained in its archive, B's same-named capture, A's other game gone"
    )
    fixture = root / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=60:size=640x360:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=60",
            "-shortest",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(fixture),
        ],
        check=True,
    )
    scope_a = {"endpoint": TTT, "team_id": team, "camera_id": camera_a["id"]}
    scope_b = {"endpoint": TTT, "team_id": team, "camera_id": camera_b["id"]}
    storage_a, archive_a = root / "a" / "storage", root / "a" / "archive"
    storage_b, archive_b = root / "b" / "storage", root / "b" / "archive"
    for path in (storage_a, archive_a, storage_b, archive_b):
        path.mkdir(parents=True)
    stage(storage_a, GROUP, fixture, rec, scope_a)
    retained = archive_a / "2026.11.28 - Flash vs Rivals (home)"
    (storage_a / GROUP).rename(retained)
    (retained / ARCHIVE_MARKER).write_text(json.dumps({"source_group": GROUP}))
    stage(storage_b, GROUP, fixture, twin, scope_b)
    # LOST_GROUP: install A discarded it, so nothing is on disk.

    banner("4. The requester asks for a clip of each recording")

    def request(recording: str) -> dict:
        return http(
            "POST",
            f"{TTT}/api/clip-requests",
            requester_jwt,
            {
                "team_id": team,
                "game_id": game,
                "recording_id": recording,
                "delivery_method": "youtube",
                "segments": [
                    {"start_time": SEGMENT[0], "end_time": SEGMENT[1], "label": "Goal"}
                ],
            },
        )

    kept, gone = request(rec), request(lost)
    assert kept["game_session_id"] is None and kept["status"] == "pending", kept
    assert http("GET", f"{TTT}/api/internal/device-link/clip-requests", cm) == []
    print("  legacy queue: empty")

    banner("5. Install B sees nothing and opens nothing")
    work_b, processor_b, youtube_b = install(
        storage_b, archive_b, manager_jwt, install_b, camera_b["id"]
    )
    assert await clip_items(work_b) == {}, "install B listed install A's requests"
    for item in (kept, gone):
        code = status_of(
            "PATCH",
            f"{TTT}/api/internal/device-link/clip-requests/recorded/{item['id']}/claim"
            f"?machine_id={install_b}&recording_id={twin}",
            cm,
        )
        assert code == 404, code
    print("  install B: no work listed, claims refused (404)")

    banner("6. Install A delivers the retained capture with FFmpeg")
    work_a, processor_a, youtube_a = install(
        storage_a, archive_a, manager_jwt, install_a, camera_a["id"]
    )
    items = await clip_items(work_a)
    assert set(items) == {kept["id"], gone["id"]}, items.keys()
    for payload in items.values():
        await processor_a._process_request(payload)
    [(_clip, seconds)] = youtube_a.uploads
    assert abs(seconds - (SEGMENT[1] - SEGMENT[0])) < 0.5, seconds
    print(f"  extracted {seconds:.2f} s clip from {retained.name}")
    done = http("GET", f"{TTT}/api/clip-requests/{kept['id']}", requester_jwt)
    assert (
        done["status"] == "fulfilled"
        and done["fulfilled_url"] == "https://youtu.be/rehearsal001"
    ), done
    assert youtube_b.uploads == []
    print(f"  request {kept['id'][:8]} fulfilled: {done['fulfilled_url']}")

    banner("7. Discarded footage stays with the camera manager")
    waiting = http("GET", f"{TTT}/api/clip-requests/{gone['id']}", requester_jwt)
    assert waiting["status"] == "pending", waiting
    claimed = sql(
        "SELECT recording_worker_claimed FROM cameras.clip_requests WHERE id = %s",
        (gone["id"],),
    )
    assert claimed == [(False,)], claimed
    manual = http(
        "PATCH",
        f"{TTT}/api/clip-requests/{gone['id']}/fulfill?manual=true",
        cm,
        {
            "fulfilled_url": "https://youtu.be/manual00001",
            "fulfilled_notes": "Cut by hand",
        },
    )
    assert manual["status"] == "fulfilled", manual
    print(f"  request {gone['id'][:8]} left unclaimed by A, fulfilled manually")
    print("\nREHEARSAL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
