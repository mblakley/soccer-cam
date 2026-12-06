"""A highlight reel left rendering recovers, against the real TTT handler (2026-12-05).

Driven through the real soccer-cam classes (TTTApiClient, TTTWorkSource,
HighlightReelProcessor) against a local TTT stack. Simulated: the recording folder on disk,
trim/concat (stubbed to write files), the YouTube upload (a mock returning an id), and the
reel's clip list (served locally, since a reel cut from real moment clips needs a game,
session and tags). Time is moved by setting the reel's lease in the local database.

Needs a local TTT backend + Supabase with the seed data (see conftest.py) and
TTT_DATABASE_URL for the lease; skips otherwise.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from video_grouper.integrations.work import HIGHLIGHT_REEL, WorkItem
from video_grouper.integrations.work.sources.ttt import TTTWorkSource
from video_grouper.task_processors.highlight_reel_processor import (
    HighlightReelProcessor,
)
from video_grouper.task_processors.tasks.ttt.highlight_reel_task import (
    HighlightReelTask,
)

pytestmark = pytest.mark.integration

DATABASE_URL = os.environ.get(
    "TTT_DATABASE_URL", "postgresql://postgres:postgres@localhost:54322/postgres"
)


@pytest.fixture
def db(ttt_backend_available):
    psycopg2 = pytest.importorskip("psycopg2")
    try:
        conn = psycopg2.connect(DATABASE_URL, connect_timeout=5)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"TTT database not reachable at TTT_DATABASE_URL: {exc}")
    conn.autocommit = True
    yield conn
    conn.close()


def _sql(db, query: str, *args):
    with db.cursor() as cur:
        cur.execute(query, args)
        return cur.fetchone() if cur.description else None


def _expire_lease(db, reel_id: str) -> None:
    _sql(
        db,
        "UPDATE media.highlight_reels SET lease_expires_at = now() - interval '1 second' "
        "WHERE id = %s",
        reel_id,
    )


def _stage_recording(storage: Path, group: str) -> None:
    """A trimmed recording folder as the pipeline leaves it (see
    tests/test_highlight_reel_processor.py::_stage_recording)."""
    from video_grouper.models import MatchInfo
    from video_grouper.utils.paths import get_trimmed_video_path

    target = storage / group
    target.mkdir(parents=True, exist_ok=True)
    (target / "match_info.ini").write_text(
        "[MATCH]\nmy_team_name = Resume\nopponent_team_name = Rivals\n"
        "location = home\nstart_time_offset = 00:05:00\n"
    )
    info = MatchInfo.from_file(str(target / "match_info.ini"))
    raw = Path(get_trimmed_video_path(str(target), info, str(storage)))
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(b"\x00" * 16)
    raw.with_name(raw.name[: -len("-raw.mp4")] + ".mp4").write_bytes(b"\x00" * 16)
    (target / "state.json").write_text(
        json.dumps({"status": "pipeline_complete", "files": {}})
    )


class _LocalClips(TTTWorkSource):
    """TTT for everything but the reel's clip list, which is served locally."""

    def __init__(self, client, machine_id: str, clips: list[dict]):
        cameras = MagicMock()
        cameras.all_ids.return_value = {}
        cameras.id_for.return_value = None
        super().__init__(client, None, cameras, machine_id=machine_id)
        self._clips = clips

    async def details(self, item):
        return {"clips": self._clips}


class _Install:
    def __init__(self, client, storage: Path, name: str, clips: list[dict]):
        self.id = str(uuid.uuid4())
        self.name = name
        client.register_machine(self.id, name)
        self.work = _LocalClips(client, self.id, clips)
        self.storage = storage
        (storage / "highlights").mkdir(parents=True, exist_ok=True)

    def processor(self, uploader) -> HighlightReelProcessor:
        return HighlightReelProcessor(
            storage_path=str(self.storage),
            config=MagicMock(),
            work=self.work,
            youtube_uploader=uploader,
        )

    async def listed(self) -> dict[str, str]:
        return {
            i.id: i.payload.get("status")
            for i in await self.work.pending([HIGHLIGHT_REEL])
        }


@pytest.fixture
def stubbed_ffmpeg():
    async def _trim(src, dst, start, duration):
        Path(dst).write_bytes(b"\x00" * 16)
        return True

    async def _combine(paths, output):
        Path(output).write_bytes(b"\x00" * 32)
        return True

    with (
        patch(
            "video_grouper.task_processors.highlight_reel_processor.trim_video",
            side_effect=_trim,
        ) as trim,
        patch(
            "video_grouper.task_processors.tasks.clips.highlight_compilation_task.combine_videos",
            side_effect=_combine,
        ),
    ):
        yield trim


CHANNEL = "UC-resume-test-channel"


def _new_reel(client) -> dict:
    return client._request(
        "POST",
        f"{client.api_base_url}/api/highlights",
        json={"title": f"Resume test {uuid.uuid4().hex[:6]}"},
    )


def _reel(client, reel_id: str) -> dict:
    return client._request("GET", f"{client.api_base_url}/api/highlights/{reel_id}")


@pytest.mark.asyncio
async def test_a_render_that_stopped_resumes_on_its_install_without_a_second_upload(
    ttt_client, db, tmp_path, stubbed_ffmpeg
):
    group = f"resume-{uuid.uuid4().hex[:8]}"
    clips = [
        {
            "id": "c1",
            "start_time": 10,
            "end_time": 20,
            "recording_group_dir": group,
        }
    ]
    a = _Install(ttt_client, tmp_path / "a", "Resume test: field laptop", clips)
    b = _Install(ttt_client, tmp_path / "b", "Resume test: home PC", clips)
    _stage_recording(a.storage, group)
    reel = _new_reel(ttt_client)
    assert reel["id"] in await a.listed()

    # A claims, cuts, and its service stops during the upload (a shutdown: no fail report).
    stopping = MagicMock()
    # One YouTube channel for the install across the restart: the resume path, not the
    # signed-in-to-another-channel refusal (tested on its own).
    stopping.channel_id.return_value = CHANNEL
    stopping.upload_video = MagicMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await a.processor(stopping).process_item(
            HighlightReelTask(ttt_id=reel["id"], payload=reel)
        )
    assert _reel(ttt_client, reel["id"])["status"] == "generating"
    claimed_by, lease_left = _sql(
        db,
        "SELECT m.machine_id::text, extract(epoch FROM r.lease_expires_at - now()) "
        "FROM media.highlight_reels r JOIN cameras.machines m ON m.id = r.claimed_machine_id "
        "WHERE r.id = %s",
        reel["id"],
    )
    assert claimed_by == a.id
    assert 15 * 60 < lease_left <= 20 * 60

    # After the restart A's poll lists its own render; B's does not.
    assert (await a.listed()).get(reel["id"]) == "generating"
    assert reel["id"] not in await b.listed()

    # A resumes: no second cut, one upload, ready.
    trims = stubbed_ffmpeg.call_count
    uploader = MagicMock()
    uploader.channel_id.return_value = CHANNEL

    def _fenced_upload(*_a, before_chunk=None, **_kw):
        before_chunk(0)  # TTT takes the fence's report (and records the channel)
        return "YTRESUME001"

    uploader.upload_video = MagicMock(side_effect=_fenced_upload)
    await a.processor(uploader).process_item(
        HighlightReelTask(ttt_id=reel["id"], payload=reel)
    )
    assert stubbed_ffmpeg.call_count == trims
    uploader.upload_video.assert_called_once()
    # The branch taken: the same render (same tag) resumed with a patient search, because the
    # stopped attempt's outcome was unknown; not refused for another channel.
    resumed = uploader.upload_video.call_args.kwargs
    assert resumed["marker"] == stopping.upload_video.call_args.kwargs["marker"]
    assert resumed["scan_waits"] == HighlightReelProcessor.SCAN_WAITS
    done = _reel(ttt_client, reel["id"])
    assert (done["status"], done["youtube_video_id"]) == ("ready", "YTRESUME001")
    # TTT has the result: the receipt is kept, marked, only so the cut ages out.
    kept = a.storage / "highlights" / "receipts" / f"{reel['id']}.json"
    assert json.loads(kept.read_text("utf-8"))["acknowledged_at"]


@pytest.mark.asyncio
async def test_a_render_nobody_finishes_goes_back_then_fails_naming_the_computer(
    ttt_client, db, tmp_path
):
    a = _Install(ttt_client, tmp_path / "a", "Resume test: garage PC", [])
    reel = _new_reel(ttt_client)
    item = WorkItem(HIGHLIGHT_REEL, reel["id"], reel)

    assert (await a.work.claim(item))["status"] == "generating"
    # Progress keeps it alive; a claim again by the same install gets it back.
    await a.work.progress(item, "trimming", 50)
    assert (await a.work.claim(item))["status"] == "generating"

    _expire_lease(db, reel["id"])
    back = _reel(ttt_client, reel["id"])  # anyone reading it lapses it
    assert (back["status"], back["retry_count"]) == ("pending", 1)
    assert back["progress_stage"] is None

    await a.work.claim(item)
    _expire_lease(db, reel["id"])
    failed = _reel(ttt_client, reel["id"])
    assert failed["status"] == "failed"
    assert failed["failure_kind"] == "render_stopped"
    (message,) = _sql(
        db, "SELECT error_message FROM media.highlight_reels WHERE id = %s", reel["id"]
    )
    assert message == (
        "Rendering stopped on Resume test: garage PC and didn't finish. "
        "Retry when that computer is on."
    )

    # Retry puts it back in the queue with a fresh lapse count.
    retried = ttt_client._request(
        "PATCH",
        f"{ttt_client.api_base_url}/api/highlights/{reel['id']}",
        json={"status": "pending", "error_message": None},
    )
    assert retried["status"] == "pending"
    assert _sql(
        db, "SELECT lapse_count FROM media.highlight_reels WHERE id = %s", reel["id"]
    ) == (0,)


@pytest.mark.asyncio
async def test_removing_the_install_hands_its_render_back(ttt_client, db, tmp_path):
    a = _Install(ttt_client, tmp_path / "a", "Resume test: old laptop", [])
    reel = _new_reel(ttt_client)
    await a.work.claim(WorkItem(HIGHLIGHT_REEL, reel["id"], reel))
    _sql(db, "DELETE FROM cameras.machines WHERE machine_id = %s", a.id)
    assert _reel(ttt_client, reel["id"])["status"] == "pending"


@pytest.mark.asyncio
async def test_only_the_install_holding_the_claim_reports(
    ttt_client, db, tmp_path, stubbed_ffmpeg
):
    """Another install's report is 409, and so is a slow run's result after its lease lapsed:
    that run keeps its upload in the receipt, and its next claim reports it (no new upload)."""
    from video_grouper.api_integrations.ttt_api import TTTApiError

    group = f"report-{uuid.uuid4().hex[:8]}"
    clips = [
        {"id": "c1", "start_time": 10, "end_time": 20, "recording_group_dir": group}
    ]
    a = _Install(ttt_client, tmp_path / "a", "Report test: field laptop", clips)
    b = _Install(ttt_client, tmp_path / "b", "Report test: home PC", clips)
    _stage_recording(a.storage, group)
    reel = _new_reel(ttt_client)
    item = WorkItem(HIGHLIGHT_REEL, reel["id"], reel)
    await a.work.claim(item)

    for report in (
        lambda w: w.progress(item, "trimming", 50),
        lambda w: w.complete(
            item, {"file_path": "x.mp4", "youtube_video_id": "YTOTHER0001"}
        ),
        lambda w: w.fail(item, "not mine"),
    ):
        with pytest.raises(TTTApiError) as refused:
            await report(b.work)
        assert refused.value.status_code == 409
    assert _reel(ttt_client, reel["id"])["status"] == "generating"

    # A renders and uploads, but stalls so long that its lease runs out and a reader lapses
    # the reel meanwhile (the family opens it): A's result is refused.
    def _stalled_upload(*args, **kwargs):
        _expire_lease(db, reel["id"])
        assert _reel(ttt_client, reel["id"])["status"] == "pending"
        return "YTLATE00001"

    uploader = MagicMock()
    uploader.upload_video = MagicMock(side_effect=_stalled_upload)
    reports: list[tuple[str, int | None]] = []

    def _spy(name, call):
        async def _wrapped(*args, **kwargs):
            try:
                result = await call(*args, **kwargs)
            except TTTApiError as exc:
                reports.append((name, exc.status_code))
                raise
            reports.append((name, 200))
            return result

        return _wrapped

    a.work.complete = _spy("complete", a.work.complete)
    a.work.fail = _spy("fail", a.work.fail)
    await a.processor(uploader).process_item(
        HighlightReelTask(ttt_id=reel["id"], payload=reel)
    )
    uploader.upload_video.assert_called_once()
    # One complete, refused; the failure report after it is refused too (nothing settles).
    assert reports[0] == ("complete", 409)
    assert reports[1:] in ([], [("fail", 409)])
    assert _reel(ttt_client, reel["id"])["status"] == "pending"
    assert (a.storage / "highlights" / "receipts" / f"{reel['id']}.json").exists()

    # Its next run claims it again and reports the upload it kept.
    again = MagicMock()
    await a.processor(again).process_item(
        HighlightReelTask(ttt_id=reel["id"], payload=reel)
    )
    again.upload_video.assert_not_called()
    done = _reel(ttt_client, reel["id"])
    assert (done["status"], done["youtube_video_id"]) == ("ready", "YTLATE00001")
