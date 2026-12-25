"""A new install starts from the moment setup finished. What the camera already
held is listed on the dashboard and downloaded only when picked; an install that
was there before keeps fetching everything it always did."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from video_grouper.cameras.dahua import DahuaCamera
from video_grouper.cameras.reolink import ReolinkCamera
from video_grouper.models import DirectoryState
from video_grouper.task_processors.camera_poller import CameraPoller
from video_grouper.utils import older_recordings
from video_grouper.utils.config import (
    CameraConfig,
    Config,
    StorageConfig,
    TTTConfig,
    load_config,
    save_config,
)
from video_grouper.web.auth_server import create_app

FORMAT = older_recordings.TIME_FORMAT
ORIGIN = {"Origin": "http://localhost:8765"}


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests use real files; conftest fakes the file system."""
    yield None


def _camera_config(name="field", ip="192.0.2.1", **extra) -> CameraConfig:
    return CameraConfig(
        name=name, type="reolink", device_ip=ip, username="a", password="p", **extra
    )


def _config(tmp_path, *cameras) -> Config:
    return Config(
        storage=StorageConfig(path=str(tmp_path)),
        cameras=list(cameras) or [_camera_config()],
    )


def _file(start: datetime, minutes: float | None = 5) -> dict:
    end = start + timedelta(minutes=minutes) if minutes is not None else None
    return {
        "path": f"/{start:%Y%m%d%H%M%S}.mp4",
        "startTime": start.strftime(FORMAT),
        "endTime": end.strftime(FORMAT) if end else "",
        "size": 1000,
    }


class FakeCamera:
    """A card of files, listed like the real ones: whatever overlaps."""

    def __init__(self, name="field", files=(), behind=timedelta(0)):
        self.name = name
        self.config = MagicMock(type="reolink")
        self.files = list(files)
        self.behind = behind
        self.connected = []
        self.is_connected = True
        self.check_availability = AsyncMock(return_value=True)

    async def get_file_list(self, start_time, end_time):
        return [
            dict(f)
            for f in self.files
            if f["startTime"] <= end_time.strftime(FORMAT)
            and max(f["endTime"], f["startTime"]) >= start_time.strftime(FORMAT)
        ]

    async def get_clock(self):
        return datetime.now() - self.behind

    def get_connected_timeframes(self):
        return self.connected

    def record_poll(self, reachable):
        pass


def _poller(tmp_path, camera, config=None) -> CameraPoller:
    queue = MagicMock(_in_progress_item=None)
    queue.get_queue_size.return_value = 0
    queue.add_work = AsyncMock()
    poller = CameraPoller(str(tmp_path), config or _config(tmp_path), camera, queue)
    poller._identity_known = True
    return poller


def _queued(poller) -> list[str]:
    """The camera paths queued so far, once each, in order."""
    calls = poller.download_processor.add_work.await_args_list
    return list(dict.fromkeys(c.args[0].metadata["path"] for c in calls))


def _set_up(tmp_path, ago=timedelta(0), name="field", configured=()):
    """Finish setup for the camera, ``ago`` in the past. Returns the moment."""
    config = _config(tmp_path, *configured, _camera_config(name, "192.0.2.9"))
    older_recordings.remember_setup(
        str(tmp_path), config, name, configured=list(configured)
    )
    moment = older_recordings.first_recording_time(str(tmp_path), name)
    if moment is not None and ago:
        moment -= ago
        older_recordings._update_camera_state(
            str(tmp_path),
            name,
            first_recording_time=moment.strftime(FORMAT),
            setup_finished_at=(datetime.now(UTC) - ago).isoformat(),
        )
    return moment


# ── What is downloaded ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_new_install_downloads_only_what_is_recorded_after_setup(tmp_path):
    moment = _set_up(tmp_path, ago=timedelta(hours=3))
    old, new = _file(moment - timedelta(days=2)), _file(moment + timedelta(hours=1))
    camera = FakeCamera(files=[old, new])
    poller = _poller(tmp_path, camera)
    await poller.discover_work()
    assert _queued(poller) == [new["path"]]

    # A restart before anything has settled, and the hourly second look.
    again = _poller(tmp_path, camera)
    await again.discover_work()
    assert old["path"] not in _queued(again)

    [listed] = older_recordings.older_recordings(str(tmp_path))["field"]
    assert listed == {**old, "status": "available"}


@pytest.mark.asyncio
async def test_the_moment_is_kept_when_the_first_poll_is_days_later(tmp_path):
    moment = _set_up(tmp_path, ago=timedelta(days=5))
    game = _file(moment + timedelta(days=1))
    poller = _poller(tmp_path, FakeCamera(files=[game]))
    await poller.discover_work()
    assert _queued(poller) == [game["path"]]


@pytest.mark.asyncio
async def test_a_recording_in_progress_when_setup_finishes_is_taken_whole(tmp_path):
    moment = _set_up(tmp_path, ago=timedelta(minutes=30))
    first = moment - timedelta(minutes=12)
    game = [_file(first + timedelta(minutes=5 * n)) for n in range(4)]
    earlier = _file(first - timedelta(minutes=30))
    camera = FakeCamera(files=[earlier, *game])
    camera.connected = [(datetime.now(UTC) - timedelta(minutes=30), None)]
    poller = _poller(tmp_path, camera)
    await poller._sync_files_from_camera()
    # The part in progress and all before it. What a camera records while it
    # is connected here is home footage, as always.
    assert _queued(poller) == [f["path"] for f in game[:3]]

    camera.connected = []
    poller = _poller(tmp_path / "field", camera)
    (tmp_path / "field").mkdir()
    (tmp_path / "field" / "camera_state.json").write_text(
        (tmp_path / "camera_state.json").read_text()
    )
    await poller._sync_files_from_camera()
    assert _queued(poller) == [f["path"] for f in game]


def test_an_always_recording_camera_is_not_followed_back_for_ever():
    moment = datetime(2026, 12, 20, 12)
    files = [_file(moment - timedelta(minutes=5 * n)) for n in range(-2, 200)]
    older = {f["path"] for f in older_recordings.older_than(files, moment)}
    kept = [f for f in files if f["path"] not in older]
    assert min(f["startTime"] for f in kept) == "2026-12-20 08:00:00"
    assert len(older) + len(kept) == len(files)


def test_a_file_that_is_still_open_is_not_older():
    moment = datetime(2026, 12, 20, 12)
    open_now = _file(moment - timedelta(minutes=20), None)
    left_open = _file(moment - timedelta(days=3), None)
    assert older_recordings.older_than([open_now, left_open], moment) == [left_open]


@pytest.mark.asyncio
async def test_a_camera_whose_clock_is_behind_loses_nothing(tmp_path):
    """Three hours behind: a game made an hour after setup is stamped two hours
    before it."""
    _set_up(tmp_path, ago=timedelta(hours=2))
    behind = timedelta(hours=3)
    camera_now = datetime.now().replace(microsecond=0) - behind
    game = _file(camera_now - timedelta(hours=1))
    old = _file(camera_now - timedelta(hours=10))
    poller = _poller(tmp_path, FakeCamera(files=[old, game], behind=behind))
    await poller.discover_work()
    assert _queued(poller) == [game["path"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "behind", [timedelta(hours=-5), timedelta(days=9000)], ids=["ahead", "never set"]
)
async def test_a_clock_that_is_ahead_or_never_set_moves_nothing(tmp_path, behind):
    moment = _set_up(tmp_path)
    poller = _poller(tmp_path, FakeCamera(behind=behind))
    await poller.discover_work()
    assert older_recordings.first_recording_time(str(tmp_path), "field") == moment
    assert not older_recordings.needs_camera_clock(str(tmp_path), "field")


def test_the_earlier_of_the_computers_clock_and_the_set_time_zone_is_used(tmp_path):
    """In a container running in UTC the two differ by hours."""
    config = _config(tmp_path)
    config.app.timezone = "Pacific/Pago_Pago"  # UTC-11: behind any computer
    older_recordings.remember_setup(str(tmp_path), config, "field", [])
    utc = datetime.now(UTC).replace(tzinfo=None)
    moment = older_recordings.first_recording_time(str(tmp_path), "field")
    assert moment is not None
    assert abs(moment - (utc - timedelta(hours=11))) < timedelta(minutes=1)


# ── Installs that were there before ───────────────────────────────────


@pytest.mark.asyncio
async def test_a_camera_with_no_stored_moment_is_fetched_whole(tmp_path):
    """An install from before this, stopped before its first file settled."""
    old = _file(datetime.now().replace(microsecond=0) - timedelta(days=200))
    poller = _poller(tmp_path, FakeCamera(files=[old]))
    await poller.discover_work()
    assert _queued(poller) == [old["path"]]
    assert older_recordings.older_recordings(str(tmp_path)) == {}


def _group(tmp_path, camera: str | None) -> None:
    group = tmp_path / "2026.12.01-10.00.00"
    group.mkdir()
    metadata = {"camera_name": camera} if camera else {}
    file = {
        "file_path": str(group / "a.mp4"),
        "start_time": "2026-12-01T10:00:00",
        "end_time": "2026-12-01T10:05:00",
        "status": "pending",
        "metadata": metadata,
    }
    (group / "state.json").write_text(
        json.dumps({"status": "pending", "files": {file["file_path"]: file}})
    )


@pytest.mark.parametrize(
    "before", ["watermark", "group", "unnamed group", "configured"]
)
def test_setup_run_again_on_a_used_install_changes_nothing(tmp_path, before):
    configured = []
    if before == "watermark":
        (tmp_path / "camera_state.json").write_text(
            json.dumps({"other": {"latest_video_time": "2026-12-01 10:00:00"}})
        )
    elif before == "configured":
        configured = [_camera_config("Field")]
    else:
        _group(tmp_path, "other" if before == "group" else None)
    assert _set_up(tmp_path, configured=configured) is None


def test_a_second_camera_starts_from_its_own_setup(tmp_path):
    _group(tmp_path, "field")
    assert _set_up(tmp_path, name="goal", configured=[_camera_config()]) is not None
    # but not one that recorded here before, or is a camera already in use
    assert _set_up(tmp_path, name="FIELD", configured=[_camera_config("x")]) is None
    same = _camera_config("y", ip="192.0.2.9")
    assert _set_up(tmp_path, name="renamed", configured=[same]) is None


def test_a_camera_set_up_again_keeps_its_first_moment(tmp_path):
    moment = _set_up(tmp_path, ago=timedelta(days=1))
    assert _set_up(tmp_path) == moment
    same = _camera_config("field", ip="192.0.2.9")
    assert _set_up(tmp_path, name="renamed", configured=[same]) == moment


@pytest.mark.asyncio
async def test_a_state_that_cannot_be_read_misses_a_poll(tmp_path, monkeypatch):
    """Never "everything on the camera" because a lock was held."""
    _set_up(tmp_path)
    old = _file(datetime.now() - timedelta(days=9))
    poller = _poller(tmp_path, FakeCamera(files=[old]))

    def held(path):
        raise TimeoutError

    monkeypatch.setattr(older_recordings, "_read", held)
    await poller.discover_work()
    assert _queued(poller) == []


def test_a_dahua_connection_event_keeps_the_pollers_progress(tmp_path):
    moment = _set_up(tmp_path)
    camera = DahuaCamera(_camera_config(), str(tmp_path))
    camera._save_state()
    assert older_recordings.first_recording_time(str(tmp_path), "field") == moment


# ── Picking older recordings ──────────────────────────────────────────


@pytest.fixture
def dashboard(tmp_path):
    config_path = tmp_path / "config.ini"
    config = _config(tmp_path)
    config.setup.onboarding_completed = True
    save_config(config, config_path)
    app = create_app(TTTConfig(), str(tmp_path), config_path=config_path)
    with TestClient(app, base_url="http://localhost:8765") as client:
        yield client


@pytest.mark.asyncio
async def test_a_picked_recording_is_downloaded_and_only_that_one(tmp_path, dashboard):
    moment = _set_up(tmp_path, ago=timedelta(hours=1)).replace(microsecond=0)
    start = moment - timedelta(days=3)
    game = [_file(start + timedelta(minutes=5 * n)) for n in range(14)]
    other = _file(moment - timedelta(days=2))
    other.pop("size")
    camera = FakeCamera(files=[*game, other])
    poller = _poller(tmp_path, camera)
    await poller.discover_work()
    assert _queued(poller) == []

    assert "2 older recordings are on the camera" in dashboard.get("/").text
    page = dashboard.get("/older-recordings").text
    assert page.count('type="checkbox"') == 2
    assert start.strftime("%Y-%m-%d") in page and "1 h 10 min" in page
    assert "Unknown" in page  # the size of the other one

    answer = dashboard.post(
        "/older-recordings",
        data={"camera": "field", "recording": [game[0]["path"]]},
        headers=ORIGIN,
    )
    assert "1 recording will download" in answer.text
    assert answer.text.count('type="checkbox"') == 1

    # The choice survives a restart, and so does the group once queued.
    poller = _poller(tmp_path, camera)
    await poller.discover_work()
    assert _queued(poller) == [f["path"] for f in game]
    group = DirectoryState(str(tmp_path / start.strftime("%Y.%m.%d-%H.%M.%S")))
    assert len(group.files) == 14
    assert {f.status for f in group.files.values()} == {"pending"}

    poller = _poller(tmp_path, camera)
    await poller.discover_work()
    assert _queued(poller) == []  # left to the state auditor now


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["pending", "downloaded"])
async def test_a_picked_recording_never_touches_the_watermark(tmp_path, status):
    """Incomplete, it must not hold back new games; complete, it must not mark
    anything as dealt with."""
    moment = _set_up(tmp_path, ago=timedelta(hours=2))
    old, new = _file(moment - timedelta(days=3)), _file(moment + timedelta(hours=1))
    camera = FakeCamera(files=[old])
    poller = _poller(tmp_path, camera)
    await poller.discover_work()
    older_recordings.set_status(str(tmp_path), "field", {old["path"]}, "picked")
    await poller.discover_work()
    [folder] = tmp_path.glob("20*")
    group = DirectoryState(str(folder))
    [path] = group.files
    await group.update_file_state(path, status=status)
    await poller._advance_completion_watermark()
    assert await poller._get_latest_processed_time() is None

    camera.files.append(new)
    await poller.discover_work()
    [folder] = [f for f in tmp_path.glob("20*") if f != folder]
    group = DirectoryState(str(folder))
    [path] = group.files
    await group.update_file_state(path, status="downloaded")
    await poller._advance_completion_watermark()
    mark = await poller._get_latest_processed_time()
    assert mark is not None and mark.strftime(FORMAT) == new["endTime"]


def test_nothing_selected_is_said(tmp_path, dashboard):
    answer = dashboard.post(
        "/older-recordings", data={"camera": "field"}, headers=ORIGIN
    )
    assert "Nothing was selected" in answer.text


def test_a_new_listing_keeps_what_was_picked(tmp_path):
    a, b, c = (_file(datetime(2026, 12, day)) for day in (1, 2, 3))
    storage = str(tmp_path)
    older_recordings.save_listing(storage, "field", [a, b])
    older_recordings.set_status(storage, "field", {a["path"]}, "picked")
    older_recordings.save_listing(storage, "field", [a, c])  # b was overwritten
    listed = older_recordings.older_recordings(storage)["field"]
    assert [(f["path"], f["status"]) for f in listed] == [
        (a["path"], "picked"),
        (c["path"], "available"),
    ]


# ── Setup itself, and what the cameras are asked ──────────────────────


def test_finishing_setup_stores_the_moment_before_the_config(tmp_path, monkeypatch):
    from video_grouper.web.setup import router

    config_path = tmp_path / "config.ini"
    storage = tmp_path / "storage"
    storage.mkdir()
    stored_when_saved = []
    real = router.save_config

    def save(config, path):
        stored_when_saved.append(
            older_recordings.first_recording_time(str(storage), "field")
        )
        real(config, path)

    monkeypatch.setattr(router, "save_config", save)
    app = create_app(TTTConfig(), str(storage), config_path=config_path)
    before = datetime.now().replace(microsecond=0)
    with TestClient(app, base_url="http://localhost:8765", headers=ORIGIN) as client:
        client.get("/setup/welcome")
        client.post("/setup/storage", data={"storage_path": str(storage)})
        client.post(
            "/setup/camera",
            data={
                "camera_type": "dahua",
                "camera_name": "field",
                "camera_ip": "192.0.2.1",
                "camera_username": "admin",
                "camera_password": "pw",
                "anyway": "1",  # nothing answers at this address
            },
        )
        client.post("/setup/finish", follow_redirects=False)
    assert load_config(config_path).cameras[0].name == "field"
    [moment] = stored_when_saved
    assert moment is not None and moment <= datetime.now()
    assert moment >= before - timedelta(hours=26)  # the set time zone's clock


def _answering(*texts) -> MagicMock:
    client = MagicMock()
    client.get = AsyncMock(
        side_effect=[
            httpx.Response(200, text=t, request=httpx.Request("GET", "http://c"))
            for t in texts
        ]
    )
    return client


@pytest.mark.asyncio
async def test_a_dahua_with_more_than_a_page_of_files_lists_them_all(tmp_path):
    def page(first, count):
        return f"found={count}\n" + "\n".join(
            f"items[{i}].FilePath=/{first + i}.dav\n"
            f"items[{i}].StartTime=2026-12-01 10:00:00\n"
            f"items[{i}].EndTime=2026-12-01 10:05:00\n"
            f"items[{i}].Length=77"
            for i in range(count)
        )

    client = _answering("result=1", "OK", page(0, 100), page(100, 20))
    camera = DahuaCamera(_camera_config(), str(tmp_path), client=client)
    files = await camera.get_file_list(datetime(2026, 12, 1), datetime(2026, 12, 2))
    assert [f["path"] for f in files] == [f"/{n}.dav" for n in range(120)]
    assert files[0]["listed_size"] == 77 and "size" not in files[0]


@pytest.mark.asyncio
async def test_the_cameras_clocks_are_read(tmp_path, monkeypatch):
    client = _answering("result=2026-12-23 21:02:32\r\n", "Error")
    dahua = DahuaCamera(_camera_config(), str(tmp_path), client=client)
    assert await dahua.get_clock() == datetime(2026, 12, 23, 21, 2, 32)
    assert await dahua.get_clock() is None

    reolink = ReolinkCamera(_camera_config(), str(tmp_path))
    now = {"year": 2026, "mon": 12, "day": 23, "hour": 21, "min": 2, "sec": 32}
    call = AsyncMock(return_value=[{"code": 0, "value": {"Time": now}}])
    monkeypatch.setattr(reolink, "_api_call", call)
    assert await reolink.get_clock() == datetime(2026, 12, 23, 21, 2, 32)
    call.return_value = None
    assert await reolink.get_clock() is None
