"""DeviceLinkProcessor against the interface (FakeDeviceLink): announce when it
takes jobs, check in every tick on an adaptive cadence, keep the
camera-enabled state, record the change counters, and run each command
acknowledge -> execute -> complete. The TTT mapping is tested in
tests/integrations/device_link/test_ttt_device_link.py."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from video_grouper.integrations.device_link import (
    CameraContact,
    CheckInReply,
    DeviceCommand,
)
from video_grouper.integrations.device_link.fake import FakeDeviceLink
from video_grouper.task_processors.device_link_processor import (
    DeviceLinkProcessor,
    job_capabilities,
)


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


def _processor(tmp_path, link, **kwargs):
    return DeviceLinkProcessor(str(tmp_path), MagicMock(), link, **kwargs)


def _executor(result=None):
    executor = MagicMock()
    executor.execute = AsyncMock(
        return_value=result or {"success": True, "message": "ok"}
    )
    return executor


@pytest.mark.asyncio
async def test_checks_in_every_tick(tmp_path):
    link = FakeDeviceLink()
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    await processor.discover_work()
    assert link.check_ins == 2


@pytest.mark.asyncio
async def test_check_in_carries_what_the_pollers_found(tmp_path):
    cameras = [
        SimpleNamespace(name="front", reachable=True),
        SimpleNamespace(name="back", reachable=False),
        # not polled here (or not yet since start-up): left out
        SimpleNamespace(name="side", reachable=None),
    ]
    link = FakeDeviceLink()
    await _processor(tmp_path, link, cameras=lambda: cameras).discover_work()
    assert link.contact_reports == [
        {
            "front": CameraContact(reachable=True),
            "back": CameraContact(reachable=False),
        }
    ]


@pytest.mark.asyncio
async def test_no_cameras_no_contacts(tmp_path):
    link = FakeDeviceLink()
    await _processor(tmp_path, link).discover_work()
    assert link.contact_reports == [{}]


@pytest.mark.asyncio
async def test_announces_capabilities_every_tick_when_taking_jobs(tmp_path):
    # The link makes register idempotent; the processor just keeps asking.
    link = FakeDeviceLink()
    processor = _processor(tmp_path, link, capabilities={"ffmpeg": True})
    await processor.discover_work()
    await processor.discover_work()
    assert link.registered == [{"ffmpeg": True}, {"ffmpeg": True}]


@pytest.mark.asyncio
async def test_does_not_announce_when_not_taking_jobs(tmp_path):
    link = FakeDeviceLink()
    await _processor(tmp_path, link).discover_work()
    assert link.registered == []
    assert link.check_ins == 1


def test_job_capabilities_come_from_local_config():
    config = MagicMock()
    config.pipeline.is_active.return_value = True
    config.camera.type = "reolink"
    config.camera.device_ip = "10.0.0.5"
    assert job_capabilities(config) == {
        "ffmpeg": True,
        "pipeline": True,
        "camera_type": "reolink",
        "camera_ip": "10.0.0.5",
    }


def test_job_capabilities_without_a_camera_omit_the_camera():
    """Setup's camera step can be skipped; an install with no camera still
    starts and announces what it can do."""
    from video_grouper.utils.config import Config, StorageConfig

    config = Config(storage=StorageConfig(path="/data"))
    assert config.cameras == []
    caps = job_capabilities(config)
    assert caps["ffmpeg"] is True
    assert "camera_type" not in caps and "camera_ip" not in caps


# ---------------------------------------------------------------------------
# Camera enabled state
# ---------------------------------------------------------------------------


def test_every_camera_enabled_before_any_check_in(tmp_path):
    assert _processor(tmp_path, FakeDeviceLink()).is_camera_enabled("cam") is True


@pytest.mark.asyncio
async def test_reply_sets_camera_state_and_unlisted_cameras_stay_enabled(tmp_path):
    link = FakeDeviceLink.replying(camera_enabled={"front": False, "back": True})
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    assert processor.is_camera_enabled("front") is False
    assert processor.is_camera_enabled("back") is True
    assert processor.is_camera_enabled("unlisted") is True


@pytest.mark.asyncio
async def test_no_news_keeps_the_last_state_and_a_new_map_replaces_it(tmp_path):
    link = FakeDeviceLink(
        [
            CheckInReply(camera_enabled={"front": False}),
            CheckInReply(camera_enabled=None),  # e.g. the lookup failed
            CheckInReply(camera_enabled={}),  # nothing listed -> all enabled
        ]
    )
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    await processor.discover_work()
    assert processor.is_camera_enabled("front") is False
    await processor.discover_work()
    assert processor.is_camera_enabled("front") is True


@pytest.mark.asyncio
async def test_logs_when_a_camera_is_disabled_here(tmp_path, caplog):
    link = FakeDeviceLink(
        [
            CheckInReply(camera_enabled={"front": True}),
            CheckInReply(camera_enabled={"front": False}),
        ]
    )
    processor = _processor(tmp_path, link)
    with caplog.at_level(logging.INFO):
        await processor.discover_work()
        assert "disabled on this machine" not in caplog.text
        await processor.discover_work()
    assert "camera front disabled on this machine" in caplog.text


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_each_command_is_acknowledged_executed_then_completed(tmp_path):
    first = DeviceCommand("c1", "restart")
    second = DeviceCommand("c2", "delete_old_files", {"older_than_days": 7})
    link = FakeDeviceLink.replying(commands=[first, second])
    order: list[tuple] = []

    async def execute(command):
        order.append(("execute", command.id))
        return {"success": True, "message": command.type}

    executor = MagicMock()
    executor.execute = AsyncMock(side_effect=execute)

    async def ack(command_id):
        order.append(("ack", command_id))
        return "delivered"

    async def complete(command_id, result):
        order.append(("complete", command_id, result))
        return "delivered"

    link.acknowledge_command = ack  # type: ignore[method-assign]
    link.complete_command = complete  # type: ignore[method-assign]

    await _processor(tmp_path, link, command_executor=executor).discover_work()

    assert order == [
        ("ack", "c1"),
        ("execute", "c1"),
        ("complete", "c1", {"success": True, "message": "restart"}),
        ("ack", "c2"),
        ("execute", "c2"),
        ("complete", "c2", {"success": True, "message": "delete_old_files"}),
    ]
    assert executor.execute.await_args_list[1].args[0] is second


@pytest.mark.asyncio
async def test_without_an_executor_a_command_is_completed_as_failed(tmp_path):
    link = FakeDeviceLink.replying(commands=[DeviceCommand("c1", "restart")])
    await _processor(tmp_path, link).discover_work()
    assert link.command_calls == [
        ("ack", "c1"),
        (
            "complete",
            "c1",
            {"success": False, "message": "Command executor not available"},
        ),
    ]


@pytest.mark.asyncio
async def test_executor_result_is_reported(tmp_path):
    link = FakeDeviceLink.replying(commands=[DeviceCommand("c1", "eject")])
    executor = _executor({"success": False, "message": "Unknown command: eject"})
    await _processor(tmp_path, link, command_executor=executor).discover_work()
    assert link.command_calls[-1] == (
        "complete",
        "c1",
        {"success": False, "message": "Unknown command: eject"},
    )


@pytest.mark.asyncio
async def test_a_command_this_application_does_not_handle_is_completed_as_failed(
    tmp_path,
):
    # The real executor, end to end: the refusal reaches complete_command as
    # a failed result, word for word, and nothing is reported as done.
    from video_grouper.api_integrations.command_executor import CommandExecutor

    link = FakeDeviceLink.replying(commands=[DeviceCommand("c1", "restart")])
    executor = CommandExecutor(MagicMock())
    await _processor(tmp_path, link, command_executor=executor).discover_work()
    assert link.command_calls == [
        ("ack", "c1"),
        (
            "complete",
            "c1",
            {"success": False, "message": "restart is not handled by this application"},
        ),
    ]


@pytest.mark.asyncio
async def test_no_commands_no_command_calls(tmp_path):
    link = FakeDeviceLink.replying(camera_enabled={"front": True})
    executor = _executor()
    await _processor(tmp_path, link, command_executor=executor).discover_work()
    assert link.command_calls == []
    executor.execute.assert_not_called()


# ---------------------------------------------------------------------------
# Loop: a link that breaks its no-raise promise doesn't stop the check-in
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_raising_check_in_is_logged_and_the_next_tick_runs(tmp_path, caplog):
    link = FakeDeviceLink(errors={"check_in": RuntimeError("bug")})
    processor = _processor(tmp_path, link)
    with caplog.at_level(logging.ERROR):
        await processor.discover_work()  # does not raise
        await processor.discover_work()
    assert link.check_ins == 2
    assert "check-in raised" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verb",
    ["register", "register_cameras", "stitch_profiles", "report_stuck_downloads"],
)
async def test_one_raising_step_does_not_skip_the_heartbeat_or_commands(
    tmp_path, verb, caplog
):
    link = FakeDeviceLink.replying(
        commands=[DeviceCommand("k-1", "restart")], errors={verb: RuntimeError("bug")}
    )
    link.camera_ids = {"front": "c-1"}
    processor = _processor(
        tmp_path,
        link,
        capabilities={"ffmpeg": True},
        cameras=lambda: [_Camera("front")],
        command_executor=_executor(),
    )
    with caplog.at_level(logging.ERROR):
        await processor.discover_work()
    assert link.check_ins == 1
    assert [c[:2] for c in link.command_calls] == [("ack", "k-1"), ("complete", "k-1")]
    assert "raised; the other steps still run" in caplog.text


@pytest.mark.asyncio
async def test_a_raising_command_does_not_skip_the_next(tmp_path):
    link = FakeDeviceLink.replying(
        commands=[DeviceCommand("k-1", "restart"), DeviceCommand("k-2", "restart")]
    )
    executor = MagicMock()
    executor.execute = AsyncMock(
        side_effect=[RuntimeError("bug"), {"success": True, "message": "ok"}]
    )
    processor = _processor(tmp_path, link, command_executor=executor)
    await processor.discover_work()
    assert ("complete", "k-2", {"success": True, "message": "ok"}) in link.command_calls


# ---------------------------------------------------------------------------
# Command reports: an outcome the other end did not get is not lost
# ---------------------------------------------------------------------------


def _one_command_then_quiet(command_id="c1"):
    """A link whose first heartbeat carries one command and later ones none
    (an acknowledged command is not offered again)."""
    return FakeDeviceLink(
        [
            CheckInReply(commands=[DeviceCommand(command_id, "skip_download")]),
            CheckInReply(),
        ]
    )


def _completes(link):
    return [c for c in link.command_calls if c[0] == "complete"]


OK = {"success": True, "message": "ok"}


@pytest.mark.asyncio
async def test_an_undelivered_result_is_sent_again_on_the_next_tick(tmp_path):
    from video_grouper.task_processors.device_link_processor import (
        UNSENT_RESULTS_FILE,
    )

    link = _one_command_then_quiet()
    link.command_outcomes["complete_command"] = ["retry", "delivered"]
    processor = _processor(tmp_path, link, command_executor=_executor(OK))

    await processor.discover_work()
    assert _completes(link) == [("complete", "c1", OK)]
    assert "c1" in json.loads((tmp_path / UNSENT_RESULTS_FILE).read_text())

    await processor.discover_work()
    assert _completes(link) == [("complete", "c1", OK)] * 2
    assert json.loads((tmp_path / UNSENT_RESULTS_FILE).read_text()) == {}

    await processor.discover_work()  # delivered: not sent a third time
    assert len(_completes(link)) == 2


@pytest.mark.asyncio
async def test_an_undelivered_result_survives_a_restart(tmp_path):
    link = _one_command_then_quiet()
    link.command_outcomes["complete_command"] = ["retry"]
    executor = _executor(OK)
    await _processor(tmp_path, link, command_executor=executor).discover_work()

    restarted = FakeDeviceLink()  # a new process: no command offered again
    await _processor(tmp_path, restarted, command_executor=executor).discover_work()
    assert _completes(restarted) == [("complete", "c1", OK)]
    executor.execute.assert_awaited_once()  # the command itself is not re-run


@pytest.mark.asyncio
async def test_a_refused_result_is_dropped_not_resent(tmp_path, caplog):
    link = _one_command_then_quiet()
    link.command_outcomes["complete_command"] = ["refused"]
    processor = _processor(tmp_path, link, command_executor=_executor(OK))
    with caplog.at_level(logging.ERROR):
        await processor.discover_work()
        await processor.discover_work()
    assert len(_completes(link)) == 1
    assert "refused by the other end" in caplog.text


@pytest.mark.asyncio
async def test_a_resent_result_the_other_end_refuses_is_dropped(tmp_path):
    link = _one_command_then_quiet()
    link.command_outcomes["complete_command"] = ["retry", "refused"]
    processor = _processor(tmp_path, link, command_executor=_executor(OK))
    for _ in range(3):
        await processor.discover_work()
    assert len(_completes(link)) == 2


@pytest.mark.asyncio
async def test_an_undelivered_result_is_given_up_after_the_max_age(tmp_path, caplog):
    from video_grouper.task_processors.device_link_processor import (
        UNSENT_RESULT_MAX_AGE,
        UNSENT_RESULTS_FILE,
    )

    stale = time.time() - UNSENT_RESULT_MAX_AGE - 60
    (tmp_path / UNSENT_RESULTS_FILE).write_text(
        json.dumps({"old": {"result": OK, "first_failed": stale}})
    )
    link = FakeDeviceLink()
    link.command_outcomes["complete_command"] = ["retry"]
    processor = _processor(tmp_path, link)
    with caplog.at_level(logging.ERROR):
        await processor.discover_work()
        await processor.discover_work()
    assert _completes(link) == [
        ("complete", "old", OK)
    ]  # tried once more, then dropped
    assert "given up" in caplog.text
    assert json.loads((tmp_path / UNSENT_RESULTS_FILE).read_text()) == {}


@pytest.mark.asyncio
async def test_results_are_not_resent_while_the_check_in_fails(tmp_path):
    from video_grouper.task_processors.device_link_processor import (
        UNSENT_RESULTS_FILE,
    )

    (tmp_path / UNSENT_RESULTS_FILE).write_text(
        json.dumps({"c1": {"result": OK, "first_failed": time.time()}})
    )
    link = FakeDeviceLink(errors={"check_in": RuntimeError("down")})
    await _processor(tmp_path, link).discover_work()
    assert _completes(link) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["retry", "refused"])
async def test_a_command_whose_acknowledgement_did_not_get_through_is_not_run(
    tmp_path, outcome
):
    link = _one_command_then_quiet()
    link.command_outcomes["acknowledge_command"] = [outcome]
    executor = _executor(OK)
    await _processor(tmp_path, link, command_executor=executor).discover_work()
    executor.execute.assert_not_called()
    assert _completes(link) == []


@pytest.mark.asyncio
async def test_a_command_offered_again_after_a_failed_acknowledgement_runs_once(
    tmp_path,
):
    command = DeviceCommand("c1", "skip_download")
    link = FakeDeviceLink(
        [
            CheckInReply(commands=[command]),
            CheckInReply(commands=[command]),
            CheckInReply(),
        ]
    )
    link.command_outcomes["acknowledge_command"] = ["retry"]
    executor = _executor(OK)
    processor = _processor(tmp_path, link, command_executor=executor)
    for _ in range(3):
        await processor.discover_work()
    executor.execute.assert_awaited_once()
    assert _completes(link) == [("complete", "c1", OK)]


@pytest.mark.asyncio
async def test_a_command_that_raises_is_still_reported_as_failed(tmp_path):
    link = _one_command_then_quiet()
    executor = MagicMock()
    executor.execute = AsyncMock(side_effect=RuntimeError("disk gone"))
    await _processor(tmp_path, link, command_executor=executor).discover_work()
    [(_, command_id, result)] = _completes(link)
    assert command_id == "c1"
    assert result["success"] is False
    assert "RuntimeError: disk gone" in result["message"]


@pytest.mark.asyncio
async def test_each_check_in_carries_this_installs_health(tmp_path):
    from unittest.mock import patch

    from video_grouper.version import __version__

    tracker = MagicMock()
    tracker.get_last_error.return_value = "disk full"
    tracker.get_error_count_24h.return_value = 3
    link = FakeDeviceLink()
    processor = _processor(tmp_path, link, error_tracker=tracker)
    with patch(
        "video_grouper.utils.system_metrics.get_system_metrics",
        return_value={"cpu_usage_percent": 7.0, "disk_free_gb": 120.5},
    ):
        await processor.discover_work()
    (health,) = link.health_reports
    assert health.cpu_usage_percent == 7.0 and health.disk_free_gb == 120.5
    assert health.version == __version__
    assert (health.last_error, health.error_count_24h) == ("disk full", 3)


class _Camera:
    def __init__(self, name, serial="SER", fail=False):
        self.name = name
        self.config = MagicMock(type="reolink")
        self._serial, self._fail = serial, fail

    async def get_device_info(self):
        if self._fail:
            raise OSError("offline")
        return {
            "serial_number": self._serial,
            "model": "RLC-81MA",
            "mac_address": "aa:bb",
        }


@pytest.mark.asyncio
async def test_registers_cameras_that_can_identify_themselves(tmp_path):
    from video_grouper.integrations.device_link import DeviceCamera

    link = FakeDeviceLink()
    link.camera_ids = {"front": "c-1"}
    cams = [_Camera("front", "SER-1"), _Camera("dark", fail=True), _Camera("x", "")]
    processor = _processor(tmp_path, link, cameras=lambda: cams)
    await processor.discover_work()
    assert link.registered_cameras == [
        [DeviceCamera("front", "SER-1", "reolink", "RLC-81MA", "aa:bb")]
    ]
    await processor.discover_work()  # registered: not again
    assert len(link.registered_cameras) == 1


@pytest.mark.asyncio
async def test_failed_camera_registration_backs_off(tmp_path, monkeypatch):
    """A failed attempt (no ids back: link refused, signed out, 404 ...) is
    retried after 5 min, doubling up to the hourly interval -- not every tick."""
    import video_grouper.task_processors.device_link_processor as dlp

    clock = [1000.0]
    monkeypatch.setattr(dlp.time, "monotonic", lambda: clock[0])
    link = FakeDeviceLink()  # returns no ids
    processor = _processor(tmp_path, link, cameras=lambda: [_Camera("front")])

    attempts = []
    for _ in range(2 * 60 * 2):  # two hours of 30 s ticks
        await processor.discover_work()
        attempts.append(len(link.registered_cameras))
        clock[0] += 30
    # tries at 0, 5, 15, 35 and 75 min (waits of 5, 10, 20, 40, then 60 min)
    assert len(link.registered_cameras) == 5
    assert attempts[:10] == [1] * 10  # nothing more in the first 5 minutes
    assert attempts[10] == 2

    link.camera_ids = {"front": "c-1"}
    clock[0] += 3600
    await processor.discover_work()
    assert len(link.registered_cameras) == 6
    clock[0] += 3599
    await processor.discover_work()
    assert len(link.registered_cameras) == 6  # success: only on a change now


@pytest.mark.asyncio
async def test_offline_cameras_are_not_asked_every_tick(tmp_path):
    asked = []

    class _Offline(_Camera):
        async def get_device_info(self):
            asked.append(1)
            raise OSError("offline")

    link = FakeDeviceLink()
    processor = _processor(tmp_path, link, cameras=lambda: [_Offline("front")])
    for _ in range(10):
        await processor.discover_work()
    assert len(asked) == 1
    assert link.registered_cameras == []


@pytest.mark.asyncio
async def test_cameras_are_not_described_when_the_link_cannot_register(tmp_path):
    from video_grouper.integrations.device_link.sources.null import NullDeviceLink

    asked = []

    class _Counting(_Camera):
        async def get_device_info(self):
            asked.append(1)
            return await super().get_device_info()

    for link in (FakeDeviceLink(registers_cameras=False), NullDeviceLink()):
        processor = _processor(tmp_path, link, cameras=lambda: [_Counting("front")])
        await processor.discover_work()
        await processor.discover_work()
    assert asked == []


@pytest.mark.asyncio
async def test_cameras_are_registered_again_only_when_what_they_say_changes(
    tmp_path, monkeypatch
):
    """Describing is local; registering asks the other end. A day of ticks
    with the same cameras registers once; a new camera registers at its next
    description."""
    import video_grouper.task_processors.device_link_processor as dlp

    clock = [1000.0]
    monkeypatch.setattr(dlp.time, "monotonic", lambda: clock[0])
    link = FakeDeviceLink()
    link.camera_ids = {"front": "c-1", "back": "c-2"}
    cams = [_Camera("front", "SER-1")]
    processor = _processor(tmp_path, link, cameras=lambda: cams)
    for _ in range(24 * 12):
        await processor.discover_work()
        clock[0] += 300
    assert len(link.registered_cameras) == 1

    cams.append(_Camera("back", "SER-2"))
    await processor.discover_work()
    assert [c.name for c in link.registered_cameras[-1]] == ["front", "back"]
    assert len(link.registered_cameras) == 2


_PROFILE = {
    "source_width": 7680,
    "source_height": 2160,
    "seam_x": 3840,
    "dx_anchors": [[0, -10], [2160, 0]],
    "metadata": {"created_utc": "2026-11-27T10:00:00+00:00"},
}


@pytest.mark.asyncio
async def test_a_pulled_profile_lands_where_the_local_calibration_writes(tmp_path):
    """Always <storage>/stitch_profile.json -- the file the calibration page
    writes -- so newer-wins compares the two calibrations, whatever
    seam_realign_profile_path says."""
    import json

    from video_grouper.utils.stitch_remap import local_profile_path

    link = FakeDeviceLink()
    link.profiles = {"front": _PROFILE}
    processor = _processor(tmp_path, link)
    processor.config.processing.seam_realign_profile_path = str(tmp_path / "x.json")
    await processor.discover_work()
    assert local_profile_path(tmp_path) == tmp_path / "stitch_profile.json"
    assert json.loads((tmp_path / "stitch_profile.json").read_text()) == _PROFILE
    assert not (tmp_path / "x.json").exists()


@pytest.mark.asyncio
async def test_different_profiles_for_two_cameras_install_neither(tmp_path):
    link = FakeDeviceLink()
    other = dict(_PROFILE, seam_x=3000)
    link.profiles = {"front": _PROFILE, "back": other}
    processor = _processor(tmp_path, link)
    processor.config.processing.seam_realign_profile_path = None
    await processor.discover_work()
    assert not (tmp_path / "stitch_profile.json").exists()


# ---------------------------------------------------------------------------
# Stuck downloads: reported when they change
# ---------------------------------------------------------------------------

_GROUP = "2026.07.01-10.00.00"


def _stuck_group(storage, files, *, name=_GROUP):
    """A group dir whose state.json holds ``files``: basename -> entry."""
    import json
    from pathlib import Path

    group_dir = Path(storage) / name
    group_dir.mkdir(parents=True, exist_ok=True)  # Path.mkdir: os.makedirs is patched
    (group_dir / "state.json").write_text(
        json.dumps(
            {
                "status": "pending",
                "files": {str(group_dir / n): e for n, e in files.items()},
            }
        ),
        encoding="utf-8",
    )


def _failing(camera="front", attempts=2, error="timed out"):
    return {
        "status": "download_failed",
        "start_time": "2026-07-01T10:00:00",
        "end_time": "2026-07-01T10:30:00",
        "failed_attempts": attempts,
        "error_message": error,
        "last_failed_at": "2026-07-01T12:00:00",
        "metadata": {"camera_name": camera},
    }


@pytest.fixture
def clock(monkeypatch):
    import video_grouper.task_processors.device_link_processor as dlp

    now = [1000.0]
    monkeypatch.setattr(dlp.time, "monotonic", lambda: now[0])
    # Each check-in measures the processor for 0.1 s: minutes over a day of them.
    monkeypatch.setattr("psutil.cpu_percent", lambda interval=None: 0.0)
    return now


@pytest.mark.asyncio
async def test_first_tick_reports_the_stuck_downloads_in_soccer_cam_terms(tmp_path):
    from video_grouper.integrations.device_link import StuckDownload

    _stuck_group(tmp_path, {"a.mp4": _failing(), "ok.mp4": {"status": "downloaded"}})
    link = FakeDeviceLink()
    await _processor(tmp_path, link).discover_work()
    assert link.stuck_reports == [
        [
            StuckDownload(
                camera="front",
                group=_GROUP,
                file_name="a.mp4",
                recorded_at="2026-07-01T10:00:00",
                failed_attempts=2,
                error="timed out",
                last_failed_at="2026-07-01T12:00:00",
            )
        ]
    ]


@pytest.mark.asyncio
async def test_an_empty_list_is_reported_on_the_first_tick(tmp_path):
    """Nothing stuck still goes out once: it clears a stale list elsewhere."""
    link = FakeDeviceLink()
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    await processor.discover_work()
    assert link.stuck_reports == [[]]


@pytest.mark.asyncio
async def test_an_unchanged_list_is_never_re_sent(tmp_path, clock):
    _stuck_group(tmp_path, {"a.mp4": _failing()})
    link = FakeDeviceLink()
    processor = _processor(tmp_path, link)
    for _ in range(24 * 60):  # a day of 60 s ticks
        await processor.discover_work()
        clock[0] += 60
    assert len(link.stuck_reports) == 1


@pytest.mark.asyncio
async def test_a_changed_list_is_sent_at_once(tmp_path, clock):
    _stuck_group(tmp_path, {"a.mp4": _failing(attempts=2)})
    link = FakeDeviceLink()
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    clock[0] += 30
    _stuck_group(tmp_path, {"a.mp4": _failing(attempts=3)})  # another round failed
    await processor.discover_work()
    clock[0] += 30
    _stuck_group(tmp_path, {"a.mp4": _failing(attempts=3, camera=None)})
    _stuck_group(tmp_path, {"b.mp4": _failing()}, name="2026.07.02-10.00.00")
    await processor.discover_work()
    assert [
        [(s.file_name, s.failed_attempts) for s in r] for r in link.stuck_reports
    ] == [
        [("a.mp4", 2)],
        [("a.mp4", 3)],
        [("a.mp4", 3), ("b.mp4", 2)],
    ]
    assert link.stuck_reports[-1][0].camera is None


@pytest.mark.asyncio
async def test_a_report_the_link_could_not_deliver_is_retried_after_a_wait(
    tmp_path, clock
):
    """Not every tick: an older TTT without the route refuses it for good."""
    link = FakeDeviceLink()
    link.accepts_stuck_reports = False
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    clock[0] += processor.STUCK_DOWNLOADS_RETRY - 1
    await processor.discover_work()
    assert len(link.stuck_reports) == 1  # refused once, not re-sent yet
    link.accepts_stuck_reports = True
    clock[0] += 1
    await processor.discover_work()
    await processor.discover_work()
    assert len(link.stuck_reports) == 2  # retried after the wait, delivered once


@pytest.mark.asyncio
async def test_new_camera_ids_resend_the_list(tmp_path, clock):
    """A stuck file whose camera had no id yet went out without it; once the
    camera registers, the same list is worth sending again."""
    _stuck_group(tmp_path, {"a.mp4": _failing()})
    link = FakeDeviceLink()  # registration gets no ids back
    processor = _processor(tmp_path, link, cameras=lambda: [_Camera("front")])
    await processor.discover_work()
    assert len(link.stuck_reports) == 1
    link.camera_ids = {"front": "c-1"}
    clock[0] += 300  # the registration retry
    await processor.discover_work()
    assert len(link.stuck_reports) == 2
    clock[0] += 3600  # nothing changed since
    await processor.discover_work()
    assert len(link.stuck_reports) == 2


@pytest.mark.asyncio
async def test_nothing_is_reported_when_the_link_has_no_account(tmp_path):
    from video_grouper.integrations.device_link.sources.null import NullDeviceLink

    _stuck_group(tmp_path, {"a.mp4": _failing()})
    off = FakeDeviceLink(registers_cameras=False)
    await _processor(tmp_path, off).discover_work()
    assert off.stuck_reports == []

    null = NullDeviceLink()
    null.report_stuck_downloads = AsyncMock()  # type: ignore[method-assign]
    await _processor(tmp_path, null).discover_work()
    null.report_stuck_downloads.assert_not_called()


@pytest.mark.asyncio
async def test_signing_back_in_reports_again_at_once(tmp_path, clock):
    _stuck_group(tmp_path, {"a.mp4": _failing()})
    link = FakeDeviceLink()
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    link.can_register_cameras = False  # signed out
    clock[0] += 30
    await processor.discover_work()
    link.can_register_cameras = True
    clock[0] += 30
    await processor.discover_work()
    assert len(link.stuck_reports) == 2


@pytest.mark.asyncio
async def test_a_raising_stuck_list_does_not_stop_the_check_in(
    tmp_path, monkeypatch, caplog
):
    import video_grouper.task_processors.device_link_processor as dlp

    def boom(storage_path):
        raise OSError("storage gone")

    monkeypatch.setattr(dlp, "list_stuck_downloads", boom)
    link = FakeDeviceLink.replying(commands=[DeviceCommand("k-1", "restart")])
    processor = _processor(tmp_path, link, command_executor=_executor())
    with caplog.at_level(logging.ERROR):
        await processor.discover_work()
    assert link.check_ins == 1
    assert [c[:2] for c in link.command_calls] == [("ack", "k-1"), ("complete", "k-1")]
    assert link.stuck_reports == []
    assert "stuck downloads report raised" in caplog.text


@pytest.mark.asyncio
async def test_stuck_downloads_are_reported_even_when_the_check_in_raises(tmp_path):
    link = FakeDeviceLink(errors={"check_in": RuntimeError("bug")})
    await _processor(tmp_path, link).discover_work()
    assert link.stuck_reports == [[]]


# ---------------------------------------------------------------------------
# Cadence: 60 s while active, 120 s -> x1.5 -> 300 s idle, announced each time
# ---------------------------------------------------------------------------


def _quiet():
    return CheckInReply(reached=True)


@pytest.mark.asyncio
async def test_idle_check_ins_back_off_to_five_minutes(tmp_path):
    link = FakeDeviceLink([_quiet()])
    processor = _processor(tmp_path, link)
    waits = []
    for _ in range(6):
        await processor.discover_work()
        waits.append(processor.poll_interval)
    # Each check-in announces the wait that follows it.
    assert link.announced == [120, 180, 270, 300, 300, 300]
    assert waits == link.announced


@pytest.mark.asyncio
async def test_local_work_in_progress_checks_in_every_minute(tmp_path):
    busy = [True]
    link = FakeDeviceLink([_quiet()])
    processor = _processor(tmp_path, link, busy=lambda: busy[0])
    for _ in range(3):
        await processor.discover_work()
    assert link.announced == [60, 60, 60]
    busy[0] = False
    await processor.discover_work()
    await processor.discover_work()
    # Idle again: the idle wait was not grown while busy.
    assert link.announced[3:] == [120, 180]


@pytest.mark.asyncio
async def test_a_game_window_checks_in_every_minute(tmp_path):
    link = FakeDeviceLink([_quiet()])
    processor = _processor(tmp_path, link, in_game_window=lambda: True)
    await processor.discover_work()
    await processor.discover_work()
    assert link.announced == [60, 60]


@pytest.mark.asyncio
async def test_a_raising_activity_check_counts_as_idle(tmp_path):
    def broken():
        raise RuntimeError("schedule cache unreadable")

    link = FakeDeviceLink([_quiet()])
    processor = _processor(tmp_path, link, busy=broken, in_game_window=broken)
    await processor.discover_work()
    assert link.announced == [120]


@pytest.mark.asyncio
async def test_a_command_brings_the_next_check_in_within_a_minute(tmp_path):
    link = FakeDeviceLink(
        [
            _quiet(),
            CheckInReply(commands=[DeviceCommand("k-1", "restart")], reached=True),
            _quiet(),
        ]
    )
    processor = _processor(tmp_path, link, command_executor=_executor())
    await processor.discover_work()  # idle: 120
    await processor.discover_work()  # announced 180, but a command came
    assert processor.poll_interval == 60
    await processor.discover_work()  # active after the command
    await processor.discover_work()  # idle again, starting over
    assert link.announced == [120, 180, 60, 120]


@pytest.mark.asyncio
async def test_a_counter_change_is_recorded_and_makes_the_next_minute_active(
    tmp_path,
):
    from video_grouper.integrations.device_link import (
        SCHEDULE,
        WORK,
        RemoteChanges,
    )

    changes = RemoteChanges()
    link = FakeDeviceLink(
        [
            CheckInReply(work_version=4, schedule_version=2, reached=True),
            CheckInReply(work_version=4, schedule_version=2, reached=True),
            CheckInReply(work_version=5, schedule_version=2, reached=True),
            CheckInReply(work_version=5, schedule_version=2, reached=True),
        ]
    )
    processor = _processor(tmp_path, link, changes=changes)
    for _ in range(4):
        await processor.discover_work()
    assert (changes.version(WORK), changes.version(SCHEDULE)) == ((0, 5), (0, 2))
    # The first counters heard are a change too (start-up).
    assert link.announced == [120, 60, 120, 60]


@pytest.mark.asyncio
async def test_a_counter_that_goes_down_is_a_change_too(tmp_path):
    """The counters are sums over the account's teams: leaving a team lowers
    them. Any difference from the last value is a change."""
    from video_grouper.integrations.device_link import WORK, RemoteChanges

    changes = RemoteChanges()
    watch = changes.watch(WORK)
    assert changes.note(work=9, schedule=4) is True
    assert watch.due()
    watch.done()
    assert changes.note(work=9, schedule=4) is False
    assert not watch.due()
    assert changes.note(work=6, schedule=4) is True
    assert watch.due()


def test_a_watch_survives_a_week_of_failures():
    """2 ** n past ~1,024 failures no longer fits a float: the exponent is
    capped, not only the result."""
    from video_grouper.integrations.device_link import WORK, RemoteChanges

    clock = [0.0]
    watch = RemoteChanges().watch(WORK, clock=lambda: clock[0])
    for _ in range(2000):
        watch.failed()
    assert watch._retry_at == watch.RETRY_MAX_SECONDS


@pytest.mark.asyncio
async def test_unsent_command_results_keep_the_minute_cadence(tmp_path):
    link = FakeDeviceLink.replying(commands=[DeviceCommand("k-1", "restart")])
    link.command_outcomes["complete_command"] = ["retry"] * 10
    processor = _processor(tmp_path, link, command_executor=_executor())
    await processor.discover_work()
    link.replies = [_quiet()]
    await processor.discover_work()
    await processor.discover_work()
    assert link.announced[1:] == [60, 60]


@pytest.mark.asyncio
async def test_nobody_to_check_in_with_means_no_calls_at_all(tmp_path):
    link = FakeDeviceLink(connected=False)
    link.camera_ids = {"front": "c-1"}
    asked = []

    class _Counting(_Camera):
        async def get_device_info(self):
            asked.append(1)
            return await super().get_device_info()

    processor = _processor(
        tmp_path,
        link,
        capabilities={"ffmpeg": True},
        cameras=lambda: [_Counting("front")],
    )
    for _ in range(3):
        await processor.discover_work()
    assert link.check_ins == 0
    assert link.registered == [] and link.registered_cameras == []
    assert link.stuck_reports == [] and asked == []


@pytest.mark.asyncio
async def test_a_throttled_check_in_waits_what_the_other_end_asked(
    tmp_path, monkeypatch
):
    import video_grouper.task_processors.device_link_processor as dlp

    slept = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(dlp.asyncio, "sleep", fake_sleep)
    link = FakeDeviceLink([CheckInReply(retry_after=9)])
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    await processor._wait()
    assert slept == [9]


@pytest.mark.asyncio
async def test_signed_out_waits_the_longest_idle_interval(tmp_path):
    from video_grouper.integrations.device_link import RemoteChanges

    changes = RemoteChanges()
    waited = []

    async def wait(timeout):
        waited.append(timeout)
        return False

    changes.wait_for_check_in_request = wait  # type: ignore[method-assign]
    processor = _processor(tmp_path, FakeDeviceLink(connected=False), changes=changes)
    await processor._wait()
    assert waited == [processor.IDLE_MAX_INTERVAL]


@pytest.mark.asyncio
async def test_check_in_now_wakes_the_wait_and_starts_idling_over(
    tmp_path, monkeypatch
):
    """A local action (a sign-in, saved settings) asks for a check-in now; it
    comes no sooner than the other end takes one (15 s after the last)."""
    import video_grouper.task_processors.device_link_processor as dlp

    clock = [1000.0]
    monkeypatch.setattr(dlp.time, "monotonic", lambda: clock[0])
    slept = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds):
        slept.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(dlp.asyncio, "sleep", fake_sleep)
    link = FakeDeviceLink([_quiet()])
    processor = _processor(tmp_path, link)
    for _ in range(3):
        await processor.discover_work()
    assert processor.poll_interval == 270
    clock[0] += 5

    waiting = asyncio.create_task(processor._wait())
    await real_sleep(0)
    processor.changes.request_check_in()
    await asyncio.wait_for(waiting, timeout=2)
    assert slept == [10]  # 15 s after the last check-in
    await processor.discover_work()
    assert link.announced[-1] == 120


@pytest.mark.asyncio
async def test_a_check_in_requested_from_another_thread_is_not_lost(tmp_path):
    import threading

    processor = _processor(tmp_path, FakeDeviceLink([_quiet()]))
    waiting = asyncio.create_task(processor.changes.wait_for_check_in_request(30))
    await asyncio.sleep(0)
    thread = threading.Thread(target=processor.changes.request_check_in)
    thread.start()
    thread.join()
    assert await asyncio.wait_for(waiting, timeout=2) is True
    # A request made while nobody waits is kept for the next wait.
    processor.changes.request_check_in()
    assert await processor.changes.wait_for_check_in_request(30) is True
    assert await processor.changes.wait_for_check_in_request(0.01) is False


# ---------------------------------------------------------------------------
# Stitch profile: at the first check-in and when the work counter moves
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_stitch_profile_is_pulled_only_when_the_work_counter_moves(
    tmp_path,
):
    pulls = []
    link = FakeDeviceLink(
        [
            CheckInReply(work_version=1, reached=True),
            CheckInReply(work_version=1, reached=True),
            CheckInReply(work_version=1, reached=True),
            CheckInReply(work_version=2, reached=True),
            CheckInReply(work_version=2, reached=True),
        ]
    )
    original = link.stitch_profiles

    async def counting():
        pulls.append(1)
        return await original()

    link.stitch_profiles = counting  # type: ignore[method-assign]
    processor = _processor(tmp_path, link)
    for _ in range(5):
        await processor.discover_work()
    assert len(pulls) == 2  # start-up, then the change


@pytest.mark.asyncio
async def test_no_stitch_profile_pull_until_a_check_in_is_answered(tmp_path):
    link = FakeDeviceLink([CheckInReply()])  # not reached (offline)
    link.profiles = {"front": _PROFILE}
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    assert not (tmp_path / "stitch_profile.json").exists()
    link.replies = [_quiet()]
    await processor.discover_work()
    assert (tmp_path / "stitch_profile.json").exists()


@pytest.mark.asyncio
async def test_a_failed_stitch_profile_pull_is_retried_without_a_change(
    tmp_path, clock
):
    """A pull that could not be answered (a camera's config timed out) does
    not use up the counter move: it is tried again after a wait, until it
    works, while the counter stays where it is."""
    link = FakeDeviceLink([CheckInReply(work_version=7, reached=True)])
    link.profiles = None  # can't say right now
    pulls = []
    original = link.stitch_profiles

    async def counting():
        pulls.append(clock[0])
        return await original()

    link.stitch_profiles = counting  # type: ignore[method-assign]
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    await processor.discover_work()  # within the retry wait: not asked
    assert len(pulls) == 1
    assert not (tmp_path / "stitch_profile.json").exists()

    link.profiles = {"front": _PROFILE}
    clock[0] += 60
    await processor.discover_work()
    assert len(pulls) == 2
    assert (tmp_path / "stitch_profile.json").exists()
    clock[0] += 3600
    await processor.discover_work()
    assert len(pulls) == 2  # installed: nothing more until the counter moves


@pytest.mark.asyncio
async def test_a_raising_stitch_profile_pull_is_retried_too(tmp_path, clock):
    link = FakeDeviceLink(
        [CheckInReply(work_version=7, reached=True)],
        errors={"stitch_profiles": RuntimeError("bug")},
    )
    link.profiles = {"front": _PROFILE}
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    del link.errors["stitch_profiles"]
    clock[0] += 60
    await processor.discover_work()
    assert (tmp_path / "stitch_profile.json").exists()


@pytest.mark.asyncio
async def test_a_camera_left_out_of_a_registration_is_retried(tmp_path, clock):
    """Two cameras, one refused (no id back): the registration is not taken as
    done, so the refused camera is registered again after the retry wait, not
    only once what the cameras say changes."""
    link = FakeDeviceLink()
    link.camera_ids = {"front": "c-1"}  # "back" gets no id
    cams = [_Camera("front", "SER-1"), _Camera("back", "SER-2")]
    processor = _processor(tmp_path, link, cameras=lambda: cams)
    await processor.discover_work()
    assert len(link.registered_cameras) == 1
    assert processor._registered_ids == {"front": "c-1"}  # the one that worked

    clock[0] += processor.CAMERA_REGISTRATION_RETRY - 1
    await processor.discover_work()
    assert len(link.registered_cameras) == 1  # waits, not every tick

    link.camera_ids["back"] = "c-2"
    clock[0] += 1
    await processor.discover_work()
    assert len(link.registered_cameras) == 2
    assert processor._registered_ids == {"front": "c-1", "back": "c-2"}
    clock[0] += 24 * 3600
    await processor.discover_work()
    assert len(link.registered_cameras) == 2  # all registered: only on a change


def test_an_equal_sum_under_another_account_is_a_new_version():
    """The counters are sums over an account's teams: another account's equal
    sum is a different state, and every consumer must see it as a change."""
    from video_grouper.integrations.device_link import WORK, RemoteChanges

    changes = RemoteChanges()
    watch = changes.watch(WORK)
    assert changes.note(work=9, schedule=4, account="a") is True
    assert watch.due()
    watch.done()
    before = changes.version(WORK)

    # Same account, same sum: quiet (an idle install fetches nothing).
    assert changes.note(work=9, schedule=4, account="a") is False
    assert changes.version(WORK) == before
    assert not watch.due()
    # A reply that can't say who it was sent as changes nothing either.
    assert changes.note(work=None, schedule=None) is False
    assert changes.version(WORK) == before

    assert changes.note(work=9, schedule=4, account="b") is True
    assert changes.version(WORK) != before
    assert watch.due()


def test_signing_out_starts_a_new_generation_once():
    from video_grouper.integrations.device_link import WORK, RemoteChanges

    changes = RemoteChanges()
    changes.note(work=9, schedule=4, account="a")
    first = changes.generation
    assert changes.note(None, None, account=None) is True
    assert changes.version(WORK) is None  # the last account's counters are gone
    assert changes.generation == first + 1
    assert changes.note(None, None, account=None) is False
    assert changes.generation == first + 1
    changes.note(work=9, schedule=4, account="a")  # back in: a new generation
    assert changes.generation == first + 2


@pytest.mark.asyncio
async def test_the_check_in_account_travels_with_the_counters(tmp_path):
    from video_grouper.integrations.device_link import WORK, RemoteChanges

    changes = RemoteChanges()
    link = FakeDeviceLink(
        [
            CheckInReply(work_version=5, reached=True, account="a"),
            CheckInReply(work_version=5),  # not reached: says nothing
            CheckInReply(work_version=5, reached=True, account="a"),
            CheckInReply(work_version=5, reached=True, account="b"),
        ]
    )
    processor = _processor(tmp_path, link, changes=changes)
    seen = []
    for _ in range(4):
        await processor.discover_work()
        seen.append(changes.version(WORK))
    assert seen[0] == seen[1] == seen[2]
    assert seen[3] != seen[2]

    link.connected = False  # signed out
    await processor.discover_work()
    assert changes.version(WORK) is None


# ---------------------------------------------------------------------------
# The user's own YouTube quota project id
# ---------------------------------------------------------------------------


def _publisher_connection(storage, project_id="soccer-cam-abc12345"):
    from video_grouper.utils.youtube_quota_project import write_quota_project

    youtube = storage / "youtube"
    youtube.mkdir(exist_ok=True)
    (youtube / "token.json").write_text(json.dumps({"client_id": "app"}))
    write_quota_project(youtube, project_id, "coach@example.com")


def _replying_as(*accounts):
    return FakeDeviceLink([CheckInReply(reached=True, account=a) for a in accounts])


@pytest.mark.asyncio
async def test_quota_project_id_is_sent_once(tmp_path, clock):
    _publisher_connection(tmp_path)
    link = FakeDeviceLink()
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    await processor.discover_work()
    assert link.quota_projects == ["soccer-cam-abc12345"]


@pytest.mark.asyncio
async def test_a_changed_project_or_account_is_sent_again(tmp_path, clock):
    _publisher_connection(tmp_path)
    link = _replying_as("u1", "u1", "u2")
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    _publisher_connection(tmp_path, "soccer-cam-new12345")
    await processor.discover_work()
    await processor.discover_work()
    assert link.quota_projects == [
        "soccer-cam-abc12345",
        "soccer-cam-new12345",
        "soccer-cam-new12345",
    ]


@pytest.mark.asyncio
async def test_no_quota_project_or_no_account_sends_nothing(tmp_path):
    link = FakeDeviceLink()
    await _processor(tmp_path, link).discover_work()
    _publisher_connection(tmp_path)
    signed_out = FakeDeviceLink(registers_cameras=False)
    await _processor(tmp_path, signed_out).discover_work()
    assert link.quota_projects == signed_out.quota_projects == []


@pytest.mark.asyncio
async def test_an_undelivered_quota_project_waits_before_the_next_try(tmp_path, clock):
    _publisher_connection(tmp_path)
    link = FakeDeviceLink()
    link.command_outcomes["report_quota_project"] = ["retry"]
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    clock[0] += 60
    await processor.discover_work()
    assert len(link.quota_projects) == 1
    clock[0] += processor.QUOTA_PROJECT_RETRY
    await processor.discover_work()
    await processor.discover_work()
    assert len(link.quota_projects) == 2


@pytest.mark.asyncio
async def test_a_refused_quota_project_is_not_sent_again(tmp_path, clock):
    _publisher_connection(tmp_path)
    link = FakeDeviceLink()
    link.command_outcomes["report_quota_project"] = ["refused"]
    processor = _processor(tmp_path, link)
    await processor.discover_work()
    clock[0] += processor.QUOTA_PROJECT_RETRY
    await processor.discover_work()
    assert len(link.quota_projects) == 1
