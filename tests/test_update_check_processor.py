"""Tests for the service-side UpdateCheckProcessor.

The service only checks and decides when. Downloading and installing belong to the
updater (update/updater.py), which it can start and tell nothing else; the tests
pin that boundary.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_grouper.task_processors.update_check_processor import (
    UpdateCheckProcessor,
    UpdateStatus,
)
from video_grouper.update import updater
from video_grouper.update.update_manager import NetworkError, UpdateError
from video_grouper.utils import service_state


@pytest.fixture(autouse=True)
def _windows_install(monkeypatch):
    """These tests cover the Windows install path; TestNotWindows below
    covers Docker / source installs."""
    monkeypatch.setattr(
        "video_grouper.task_processors.update_check_processor.installs_on_this_platform",
        lambda: True,
    )


SAMPLE_VERSION_INFO = {
    "version": "0.3.7",
    "tag_name": "v0.3.7",
    "release_date": "2026-05-27T00:00:00Z",
    "release_notes": "release notes",
    "assets": [
        {
            "name": "SoccerCamService.exe",
            "browser_download_url": "https://x/SoccerCamService.exe",
            "size": 50_000_000,
            "digest": "sha256:aaaa",
        },
        {
            "name": "SoccerCamTray.exe",
            "browser_download_url": "https://x/SoccerCamTray.exe",
            "size": 40_000_000,
            "digest": "sha256:bbbb",
        },
        {
            "name": "SoccerCamSetup.exe",
            "browser_download_url": "https://x/SoccerCamSetup.exe",
            "size": 90_000_000,
            "digest": "sha256:cccc",
        },
    ],
}


def _make_config(
    *,
    github_repo: str = "mblakley/soccer-cam",
    update_api_url: str | None = None,
    auto_update: bool = True,
) -> MagicMock:
    cfg = MagicMock()
    cfg.app.github_repo = github_repo
    cfg.app.update_api_url = update_api_url
    cfg.app.auto_update = auto_update
    return cfg


async def _always_idle() -> tuple[bool, str | None]:
    return True, None


async def _always_busy() -> tuple[bool, str | None]:
    return False, "download_queue=2"


@pytest.fixture
def processor(tmp_path):
    return UpdateCheckProcessor(
        storage_path=str(tmp_path),
        config=_make_config(),
        current_version="0.3.6",
        quiescence_check=_always_idle,
    )


class FakeUpdater:
    """Stands in for the updater service: each run takes the next step."""

    def __init__(self):
        self.runs = 0
        self.result: dict = {}
        self.version = "0.3.7"  # the newest release
        self.error: str | None = None

    async def request(self):
        self.runs += 1
        if self.error:
            raise UpdateError(self.error)
        if self.result.get("staged") == self.version:
            self.result = {**self.result, "outcome": "installing", "staged": None}
        else:
            self.result = {
                "outcome": "staged",
                "staged": self.version,
                "version": self.version,
                "digest": "sha256:cccc",
            }
        return self.result


@pytest.fixture(autouse=True)
def fake_updater(monkeypatch, tmp_path):
    fake = FakeUpdater()
    monkeypatch.setattr(updater, "request", fake.request)
    monkeypatch.setattr(updater, "last_result", lambda: fake.result)
    monkeypatch.setattr(updater, "folder", lambda: tmp_path / "update")
    return fake


def _make_manager_mock(tmp_path, *, version_info=SAMPLE_VERSION_INFO):
    """Patch ``UpdateManager`` so a check needs no network."""
    instance = MagicMock()
    instance.check_for_updates = AsyncMock(return_value=(True, version_info))
    instance.download_update = AsyncMock()
    return instance


def _never_installs_itself(instance):
    instance.download_update.assert_not_called()
    instance.spawn_installer.assert_not_called()


class TestRunOneCheck:
    @pytest.mark.asyncio
    async def test_the_updater_downloads_and_installs(
        self, processor, tmp_path, fake_updater
    ):
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            instance = _make_manager_mock(tmp_path)
            MockMgr.return_value = instance

            await processor._run_one_check()

        assert processor._pending_version == "0.3.7"
        assert processor._pending_digest == "sha256:cccc"
        assert processor._last_check_outcome == "spawned"
        assert fake_updater.runs == 2  # one downloads, one installs
        _never_installs_itself(instance)

    @pytest.mark.asyncio
    async def test_config_does_not_say_where_updates_come_from(self, tmp_path):
        """The updater does not read config.ini, which the service can write; the
        check must look where the updater looks."""
        config = _make_config(github_repo="x/y", update_api_url="http://elsewhere/")
        proc = UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=config,
            current_version="0.3.6",
            quiescence_check=_always_idle,
        )
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            MockMgr.return_value = _make_manager_mock(tmp_path)
            await proc._run_one_check()
        assert MockMgr.call_args.kwargs["github_repo"] == updater.GITHUB_REPO
        assert MockMgr.call_args.kwargs["api_url_override"] is None
        assert updater.GITHUB_REPO in proc.build_status().source_url

    @pytest.mark.asyncio
    async def test_shutdown_callback_fires_after_spawn(self, tmp_path):
        shutdown = MagicMock()
        proc = UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=_make_config(),
            current_version="0.3.6",
            quiescence_check=_always_idle,
            shutdown_callback=shutdown,
        )
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            MockMgr.return_value = _make_manager_mock(tmp_path)
            await proc._run_one_check()

        shutdown.assert_called_once()

    @pytest.mark.asyncio
    async def test_the_service_keeps_running_when_the_updater_fails(
        self, tmp_path, fake_updater
    ):
        shutdown = MagicMock()
        proc = UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=_make_config(),
            current_version="0.3.6",
            quiescence_check=_always_idle,
            shutdown_callback=shutdown,
        )
        fake_updater.error = "digest_mismatch"
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            MockMgr.return_value = _make_manager_mock(tmp_path)
            await proc._run_one_check()

        assert proc._last_check_outcome == "failed"
        assert proc._last_check_error == "digest_mismatch"
        shutdown.assert_not_called()

    @pytest.mark.asyncio
    async def test_work_that_starts_during_the_download_is_not_cut_off(
        self, tmp_path, fake_updater
    ):
        answers = iter([(True, None), (False, "video=1")])

        async def busy_later():
            return next(answers)

        proc = UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=_make_config(),
            current_version="0.3.6",
            quiescence_check=busy_later,
        )
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            MockMgr.return_value = _make_manager_mock(tmp_path)
            await proc._run_one_check()
            assert proc._last_check_outcome == "deferred"
            assert fake_updater.runs == 1

            proc.quiescence_check = _always_idle
            await proc._run_one_check()  # downloaded already: installs
        assert proc._last_check_outcome == "spawned"
        assert fake_updater.runs == 2

    @pytest.mark.asyncio
    async def test_auto_update_false_never_installs_unasked(
        self, tmp_path, fake_updater
    ):
        """Starting the updater again would install what it holds, so a second
        check must not start it."""
        proc = UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=_make_config(auto_update=False),
            current_version="0.3.6",
            quiescence_check=_always_idle,
        )
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            MockMgr.return_value = _make_manager_mock(tmp_path)
            await proc._run_one_check()
            await proc._run_one_check()

        assert proc._pending_version == "0.3.7"
        assert proc._last_check_outcome == "pending_user_approval"
        assert fake_updater.runs == 1

    @pytest.mark.asyncio
    async def test_apply_takes_a_release_that_came_out_since(
        self, processor, fake_updater
    ):
        fake_updater.result = {"staged": "0.3.7", "outcome": "staged"}
        fake_updater.version = "0.3.8"
        processor._pending_version = "0.3.7"
        processor._pending_download_path = "x"
        ok, _ = await processor.apply_pending()
        await processor._applying
        assert ok and fake_updater.runs == 2
        assert processor._last_check_outcome == "spawned"
        assert processor._pending_version == "0.3.8"

    @pytest.mark.asyncio
    async def test_no_update_clears_outcome(self, processor):
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            instance = MockMgr.return_value
            instance.check_for_updates = AsyncMock(return_value=(False, None))

            await processor._run_one_check()

        assert processor._last_check_outcome == "skipped"
        assert processor._pending_version is None

    @pytest.mark.asyncio
    async def test_quiescence_defer_records_reason(self, tmp_path):
        proc = UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=_make_config(),
            current_version="0.3.6",
            quiescence_check=_always_busy,
        )
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            instance = MockMgr.return_value
            instance.check_for_updates = AsyncMock(
                return_value=(True, SAMPLE_VERSION_INFO)
            )
            instance.download_update = AsyncMock()

            await proc._run_one_check()

        assert proc._last_check_outcome == "deferred"
        assert proc._last_check_deferred_reason == "download_queue=2"
        # Pending version is still surfaced so the dashboard can show
        # "0.3.7 detected, deferred until idle".
        assert proc._pending_version == "0.3.7"
        instance.download_update.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_busy_check_keeps_the_staged_installers_version(self, tmp_path):
        """With 0.3.7 staged, a busy check that finds 0.3.8 must not relabel
        the staged artifact: /apply launches what is staged."""
        proc = UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=_make_config(),
            current_version="0.3.6",
            quiescence_check=_always_busy,
        )
        proc._pending_version = "0.3.7"
        proc._pending_download_path = str(tmp_path)
        newer = {**SAMPLE_VERSION_INFO, "version": "0.3.8"}
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            instance = MockMgr.return_value
            instance.check_for_updates = AsyncMock(return_value=(True, newer))
            instance.download_update = AsyncMock()

            await proc._run_one_check()

        assert proc._last_check_outcome == "deferred"
        assert proc._pending_version == "0.3.7"
        instance.download_update.assert_not_called()

    @pytest.mark.asyncio
    async def test_network_error_recorded(self, processor):
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            instance = MockMgr.return_value
            instance.check_for_updates = AsyncMock(side_effect=NetworkError("offline"))

            await processor._run_one_check()

        assert processor._last_check_outcome == "failed"
        assert processor._last_check_error is not None
        assert "offline" in processor._last_check_error

    @pytest.mark.asyncio
    async def test_journal_entry_appended(self, processor, tmp_path):
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            MockMgr.return_value = _make_manager_mock(tmp_path)

            await processor._run_one_check()

        journal_file = tmp_path / "logs" / "update_history.jsonl"
        assert journal_file.exists()
        lines = journal_file.read_text().splitlines()
        assert len(lines) == 1


class TestBuildStatus:
    def test_status_initial_state(self, processor):
        status = processor.build_status()
        assert isinstance(status, UpdateStatus)
        assert status.current_version == "0.3.6"
        assert status.auto_update is True
        assert status.pending_version is None
        assert status.currently_checking is False
        assert status.last_check_at is None

    @pytest.mark.asyncio
    async def test_status_reflects_completed_check(self, processor, tmp_path):
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            MockMgr.return_value = _make_manager_mock(tmp_path)

            await processor._run_one_check()

        status = processor.build_status()
        assert status.pending_version == "0.3.7"
        assert status.last_check_outcome == "spawned"
        assert status.last_check_at is not None

    def test_status_source_when_env_set(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SOCCER_CAM_UPDATE_API_URL", "http://127.0.0.1:9876/r/l")
        proc = UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=_make_config(),
            current_version="0.3.6",
            quiescence_check=_always_idle,
        )
        status = proc.build_status()
        assert status.source == "env"
        assert status.source_url == "http://127.0.0.1:9876/r/l"


class TestImmediateCheckSignal:
    def test_request_immediate_check_is_idempotent(self, processor):
        processor.request_immediate_check()
        processor.request_immediate_check()
        # No raise, no state corruption. Event is set once.
        assert processor._immediate_check.is_set()


class TestNsisMarkerConsumption:
    @pytest.fixture
    def notes(self, monkeypatch):
        values: dict[str, str] = {}
        monkeypatch.setattr(service_state, "read", values.get)
        monkeypatch.setattr(service_state, "clear", lambda name: values.pop(name, None))
        return values

    def test_complete_marker_journaled_as_installed(self, processor, tmp_path, notes):
        notes[service_state.INSTALL_PHASE] = "complete"

        processor._consume_nsis_marker()

        assert processor._nsis_phase_from_last_install == "complete"
        assert notes == {}

        journal_file = tmp_path / "logs" / "update_history.jsonl"
        assert journal_file.exists()
        lines = [line for line in journal_file.read_text().splitlines() if line.strip()]
        assert len(lines) == 1
        import json

        entry = json.loads(lines[0])
        assert entry["outcome"] == "installed"
        assert entry["nsis_phase"] == "complete"

    def test_partial_marker_journaled_as_failed(self, processor, tmp_path, notes):
        notes[service_state.INSTALL_PHASE] = "files-copied"

        processor._consume_nsis_marker()

        import json

        journal_file = tmp_path / "logs" / "update_history.jsonl"
        entry = json.loads(journal_file.read_text().splitlines()[0])
        assert entry["outcome"] == "failed"
        assert entry["nsis_phase"] == "files-copied"
        assert "files-copied" in entry["error"]

    def test_missing_marker_does_nothing(self, processor, tmp_path, notes):
        processor._consume_nsis_marker()
        assert processor._nsis_phase_from_last_install is None
        journal_file = tmp_path / "logs" / "update_history.jsonl"
        assert not journal_file.exists()

    def test_status_surfaces_nsis_phase(self, processor, notes):
        notes[service_state.INSTALL_PHASE] = "complete"

        processor._consume_nsis_marker()
        status = processor.build_status()
        assert status.nsis_phase_from_last_install == "complete"


class TestCheckOff:
    """``auto_update = false`` turns off the check itself, not only the install."""

    def _proc(self, tmp_path, auto_update):
        return UpdateCheckProcessor(
            storage_path=str(tmp_path),
            config=_make_config(auto_update=auto_update),
            current_version="0.3.6",
            quiescence_check=_always_idle,
        )

    @pytest.mark.asyncio
    async def test_no_request_leaves_when_auto_update_is_off(self, tmp_path):
        proc = self._proc(tmp_path, auto_update=False)
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            await proc.discover_work()
            await proc.discover_work()
        MockMgr.assert_not_called()
        assert proc._last_check_outcome == "disabled"
        assert proc._pending_version is None

    @pytest.mark.asyncio
    async def test_a_check_the_user_asks_for_still_runs_and_waits(self, tmp_path):
        proc = self._proc(tmp_path, auto_update=False)
        proc.request_immediate_check()
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            instance = _make_manager_mock(tmp_path)
            MockMgr.return_value = instance
            await proc.discover_work()
            # Only the one requested check: the next scheduled tick is off again.
            await proc.discover_work()
        assert MockMgr.call_count == 1
        _never_installs_itself(instance)
        assert proc._pending_version == "0.3.7"

    @pytest.mark.asyncio
    async def test_a_request_from_a_web_worker_thread_wakes_the_loop(self, tmp_path):
        """FastAPI runs sync handlers in a thread pool; the request must still
        wake the loop waiting out a long poll interval."""
        import threading

        proc = self._proc(tmp_path, auto_update=False)
        proc.poll_interval = 3600
        checks = 0
        second = asyncio.Event()

        async def counting_discover():
            nonlocal checks
            checks += 1
            if checks == 2:
                second.set()

        proc.discover_work = counting_discover
        runner = asyncio.create_task(proc._run())
        while checks < 1:
            await asyncio.sleep(0)
        # Fire from a thread while the loop is idle in its selector, the way a
        # web request arrives; the loop must wake now, not at its next timer.
        timer = threading.Timer(0.2, proc.request_immediate_check)
        loop = asyncio.get_running_loop()
        started = loop.time()
        timer.start()
        try:
            await asyncio.wait_for(second.wait(), timeout=3)
        finally:
            runner.cancel()
            timer.join()
        assert checks == 2
        assert loop.time() - started < 1.5

    @pytest.mark.asyncio
    async def test_the_next_tick_keeps_a_requested_checks_outcome(self, tmp_path):
        """The dashboard shows the requested check's result, not "disabled"."""
        proc = self._proc(tmp_path, auto_update=False)
        proc.request_immediate_check()
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            MockMgr.return_value = _make_manager_mock(tmp_path)
            await proc.discover_work()
            outcome = proc._last_check_outcome
            await proc.discover_work()
        assert outcome != "disabled"
        assert proc._last_check_outcome == outcome
        assert proc.build_status().pending_version == "0.3.7"

    @pytest.mark.asyncio
    async def test_scheduled_checks_run_when_auto_update_is_on(self, tmp_path):
        proc = self._proc(tmp_path, auto_update=True)
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            instance = _make_manager_mock(tmp_path)
            instance.check_for_updates = AsyncMock(return_value=(False, None))
            MockMgr.return_value = instance
            await proc.discover_work()
        MockMgr.assert_called_once()


class TestNotWindows:
    """Docker / source installs: a newer release is reported, never
    downloaded or run (the asset is the Windows installer)."""

    @pytest.fixture(autouse=True)
    def _not_windows(self, monkeypatch):
        monkeypatch.setattr(
            "video_grouper.task_processors.update_check_processor.installs_on_this_platform",
            lambda: False,
        )

    @pytest.mark.asyncio
    async def test_a_newer_release_is_reported_not_downloaded(
        self, processor, tmp_path, fake_updater
    ):
        with patch(
            "video_grouper.task_processors.update_check_processor.UpdateManager"
        ) as MockMgr:
            instance = _make_manager_mock(tmp_path)
            MockMgr.return_value = instance
            await processor._run_one_check()

        _never_installs_itself(instance)
        assert fake_updater.runs == 0
        assert processor._last_check_outcome == "available"
        assert processor._pending_version == "0.3.7"
        status = processor.build_status()
        assert status.can_install is False
        assert status.pending_download_path is None

    @pytest.mark.asyncio
    async def test_apply_refuses_and_says_what_to_do(self, processor, fake_updater):
        processor._pending_version = "0.3.7"
        processor._pending_download_path = "/tmp/x"
        ok, message = await processor.apply_pending()
        assert ok is False
        assert "docker pull" in message
        assert fake_updater.runs == 0


@pytest.mark.parametrize(
    ("platform", "frozen", "expected"),
    [
        ("win32", True, True),  # the installed Windows app
        ("win32", False, False),  # a source checkout on Windows
        ("linux", False, False),  # Docker / source
        ("linux", True, False),
    ],
)
def test_only_the_installed_windows_app_installs(
    monkeypatch, platform, frozen, expected
):
    import sys

    from video_grouper.task_processors import update_check_processor as ucp

    monkeypatch.undo()  # drop the autouse Windows override; test the real predicate
    monkeypatch.setattr(sys, "platform", platform)
    if frozen:
        monkeypatch.setattr(sys, "frozen", True, raising=False)
    else:
        monkeypatch.delattr(sys, "frozen", raising=False)
    assert ucp.installs_on_this_platform() is expected


@pytest.mark.asyncio
async def test_a_reported_version_clears_when_no_longer_newer(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "video_grouper.task_processors.update_check_processor.installs_on_this_platform",
        lambda: False,
    )
    proc = UpdateCheckProcessor(
        storage_path=str(tmp_path),
        config=_make_config(),
        current_version="0.3.6",
        quiescence_check=_always_idle,
    )
    proc._pending_version = "0.3.7"
    with patch(
        "video_grouper.task_processors.update_check_processor.UpdateManager"
    ) as MockMgr:
        instance = _make_manager_mock(tmp_path)
        instance.check_for_updates = AsyncMock(return_value=(False, None))
        MockMgr.return_value = instance
        await proc._run_one_check()
    assert proc._pending_version is None
