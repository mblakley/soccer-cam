"""Tests for the CameraPoller processor."""

import json
import logging
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
import pytz

from video_grouper.integrations.recordings.fake import FakeRecordingSink
from video_grouper.models import DirectoryState, RecordingFile
from video_grouper.task_processors.camera_poller import (
    CameraPoller,
    _identify_runt_recordings,
    find_group_directory,
)
from video_grouper.utils.config import (
    AppConfig,
    AutocamConfig,
    CameraConfig,
    CloudSyncConfig,
    Config,
    LoggingConfig,
    NtfyConfig,
    PlayMetricsConfig,
    ProcessingConfig,
    RecordingConfig,
    StorageConfig,
    TeamSnapConfig,
    YouTubeConfig,
)


@pytest.fixture
def temp_storage():
    """Create a temporary storage directory for tests."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def mock_config(temp_storage):
    """Create a mock configuration."""
    return Config(
        cameras=[
            CameraConfig(
                name="default",
                type="dahua",
                device_ip="127.0.0.1",
                username="admin",
                password="password",
            )
        ],
        storage=StorageConfig(path=temp_storage),
        recording=RecordingConfig(),
        processing=ProcessingConfig(),
        logging=LoggingConfig(),
        app=AppConfig(
            storage_path=temp_storage,
            check_interval_seconds=1,
            timezone="America/New_York",
        ),
        teamsnap=TeamSnapConfig(enabled=False, team_id="1", my_team_name="Team A"),
        teamsnap_teams=[],
        playmetrics=PlayMetricsConfig(
            enabled=False, username="user", password="pass", team_name="Team A"
        ),
        playmetrics_teams=[],
        ntfy=NtfyConfig(enabled=False, server_url="http://ntfy.sh", topic="test"),
        youtube=YouTubeConfig(enabled=False),
        autocam=AutocamConfig(enabled=False),
        cloud_sync=CloudSyncConfig(enabled=False),
    )


@pytest.fixture
def mock_camera():
    """Create a mock camera."""
    camera = Mock()
    camera.check_availability = AsyncMock(return_value=True)
    camera.get_file_list = AsyncMock(return_value=[])
    camera.get_file_size = AsyncMock(return_value=0)
    camera.get_connected_timeframes = Mock(return_value=[])
    camera.download_file = AsyncMock(return_value=True)
    camera.stop_recording = AsyncMock(return_value=True)
    camera.start_recording = AsyncMock(return_value=True)
    camera.get_recording_status = AsyncMock(return_value=True)
    camera.delete_files = AsyncMock(return_value=0)
    camera.supports_file_deletion = True
    camera.is_connected = True
    camera.close = AsyncMock()
    camera.name = "default"
    cam_config = Mock()
    cam_config.type = "dahua"
    cam_config.name = "default"
    camera.config = cam_config
    return camera


def _make_poller(temp_storage, mock_config, mock_camera, mock_download_processor=None):
    """Helper to create a CameraPoller with common defaults."""
    if mock_download_processor is None:
        mock_download_processor = Mock()
        mock_download_processor.get_queue_size = Mock(return_value=0)
        mock_download_processor._in_progress_item = None
    return CameraPoller(temp_storage, mock_config, mock_camera, mock_download_processor)


@pytest.mark.asyncio
async def test_simultaneous_camera_segments_stay_in_separate_directories(
    tmp_path, mock_config, mock_camera
):
    other_config = mock_config.camera.model_copy(update={"name": "second"})
    mock_config.cameras.append(other_config)
    other_camera = Mock(wraps=mock_camera, name="Fixture camera")
    other_camera.name = "second"
    other_camera.config = other_config
    first = _make_poller(str(tmp_path), mock_config, mock_camera)
    second = _make_poller(str(tmp_path), mock_config, other_camera)
    recordings = FakeRecordingSink()
    first.recordings = second.recordings = recordings
    for poller in (first, second):
        poller.download_processor.add_work = AsyncMock()
        poller.camera.get_file_list = AsyncMock(
            return_value=[
                {
                    "path": "/segment-a.mp4",
                    "startTime": "2026-06-01 13:00:00",
                    "endTime": "2026-06-01 13:02:00",
                },
                {
                    "path": "/segment-b.mp4",
                    "startTime": "2026-06-01 13:02:00",
                    "endTime": "2026-06-01 13:04:00",
                },
            ]
        )
        await poller._sync_files_from_camera()

    assert recordings.found_by_camera == ["default", "second"]
    first_dir, second_dir = (group for group, _ in recordings.found)
    assert first_dir != second_dir
    assert DirectoryState(first_dir).camera_names == {"default"}
    assert DirectoryState(second_dir).camera_names == {"second"}
    for group, files in recordings.found:
        assert {Path(item.file_path).name for item in files} == {
            "segment-a.mp4",
            "segment-b.mp4",
        }
        assert len(DirectoryState(group).files) == 2

    await first._sync_files_from_camera()
    await second._sync_files_from_camera()
    assert len(recordings.found) == 2


class TestCameraPoller:
    """Test cases for CameraPoller class."""

    @pytest.mark.asyncio
    async def test_camera_poller_initialization(
        self, temp_storage, mock_config, mock_camera
    ):
        """Test CameraPoller initialization."""
        mock_download_processor = Mock()
        poller = CameraPoller(
            temp_storage,
            mock_config,
            mock_camera,
            mock_download_processor,
            poll_interval=5,
        )

        assert poller.storage_path == temp_storage
        assert poller.config == mock_config
        assert poller.camera == mock_camera
        assert poller.download_processor == mock_download_processor
        assert poller.poll_interval == 5

    @pytest.mark.asyncio
    async def test_set_download_processor(self, temp_storage, mock_config, mock_camera):
        """Test setting download processor reference."""
        mock_download_processor = Mock()
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        assert poller.download_processor == mock_download_processor

    @pytest.mark.asyncio
    async def test_discover_work_camera_unavailable(
        self, temp_storage, mock_config, mock_camera
    ):
        """Test discover_work when camera is unavailable."""
        mock_camera.check_availability.return_value = False

        mock_download_processor = Mock()
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        # Should handle unavailable camera gracefully
        await poller.discover_work()

        mock_camera.check_availability.assert_called_once()
        mock_camera.get_file_list.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_recording_keeps_the_settings_the_camera_arrived_with(
        self, temp_storage, mock_config, mock_camera, mock_file_system
    ):
        mock_file_system["makedirs"].side_effect = lambda p, *a, **kw: Path(p).mkdir(
            parents=True, exist_ok=True
        )
        mock_file_system["exists"].side_effect = os.path.lexists
        mock_camera.config.serial = "SECRET"
        audio = {"on": 0}

        async def read_settings():
            return {"Enc": {"audio": audio["on"]}}

        async def match_sound():
            audio["on"] = 1
            return "done"

        def listed(minute):
            return {
                "path": f"/a{minute}.dav",
                "startTime": f"2026-06-06 10:{minute}:00",
                "endTime": f"2026-06-06 10:{minute + 5}:00",
            }

        def kept():
            return {
                os.path.basename(path): row["metadata"].get("camera_settings")
                for state in Path(temp_storage).glob("*/state.json")
                for path, row in json.loads(state.read_text())["files"].items()
            }

        mock_camera.read_settings = AsyncMock(side_effect=OSError("no answer"))
        mock_camera.match_sound = AsyncMock(return_value="recording")
        mock_camera.get_device_info = AsyncMock(
            return_value={
                "model": "M",
                "firmware_version": "v1",
                "serial_number": "SECRET",
            }
        )
        mock_camera.get_file_list = AsyncMock(return_value=[listed(10)])
        poller = _make_poller(temp_storage, mock_config, mock_camera)
        poller.download_processor.add_work = AsyncMock()
        poller._should_reconcile = lambda: False
        await poller.discover_work()
        assert kept() == {"a10.dav": None}  # fetched all the same
        poller.download_processor.add_work.assert_awaited_once()

        mock_camera.read_settings = AsyncMock(side_effect=read_settings)
        mock_camera.match_sound = match_sound
        mock_camera.get_file_list.return_value = [listed(10), listed(15)]
        await poller.discover_work()
        mock_camera.get_file_list.return_value.append(listed(20))
        await poller.discover_work()
        mock_camera.read_settings.assert_awaited_once()
        settings = kept()
        read_at = settings["a15.dav"].pop("read_at")
        assert datetime.fromisoformat(read_at).tzinfo is not None
        assert settings["a15.dav"] == {
            "version": 1,
            "source": "read_when_fetched",
            "model": "M",
            "firmware": "v1",
            "blocks": {"Enc": {"audio": 0}},  # recorded before sound was turned on
        }
        assert settings["a20.dav"]["read_at"] == read_at

    @pytest.mark.asyncio
    async def test_sound_is_set_once_each_time_the_camera_connects(
        self, temp_storage, mock_config, mock_camera
    ):
        mock_camera.sound_failed = False
        mock_camera.match_sound = AsyncMock(
            side_effect=["recording", "failed", "done", "done"]
        )
        poller = _make_poller(temp_storage, mock_config, mock_camera)
        failed = []
        for _ in range(4):  # until it works, then no more
            await poller.discover_work()
            failed.append(mock_camera.sound_failed)
        assert mock_camera.match_sound.await_count == 3
        assert failed == [False, True, False, False]

        mock_camera.check_availability.return_value = False
        await poller.discover_work()
        assert mock_camera.match_sound.await_count == 3
        mock_camera.check_availability.return_value = True
        await poller.discover_work()
        assert mock_camera.match_sound.await_count == 4

    @pytest.mark.asyncio
    async def test_sync_files_from_camera_no_files(
        self, temp_storage, mock_config, mock_camera
    ):
        """Test syncing when no files are found."""
        mock_camera.get_file_list.return_value = []

        mock_download_processor = Mock()
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()

        mock_camera.get_file_list.assert_called_once()

    @pytest.mark.asyncio
    async def test_sync_files_from_camera_with_files(
        self, temp_storage, mock_config, mock_camera
    ):
        """Test syncing files from camera."""
        # Mock file list from camera
        mock_files = [
            {
                "path": "/test1.dav",
                "startTime": "2023-01-01 10:00:00",
                "endTime": "2023-01-01 10:05:00",
            }
        ]
        mock_camera.get_file_list.return_value = mock_files

        # Create mock download processor
        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()

        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()

        # Verify file was processed and queued for download
        mock_download_processor.add_work.assert_called_once()
        queued_file = mock_download_processor.add_work.call_args[0][0]
        assert isinstance(queued_file, RecordingFile)
        assert queued_file.file_path.endswith("test1.dav")

    @pytest.mark.asyncio
    async def test_sync_excludes_isolated_runt(
        self, temp_storage, mock_config, mock_camera
    ):
        """An isolated short recording is dropped before reaching the queue."""
        mock_camera.get_file_list.return_value = [
            {
                "path": "/stub.dav",
                "startTime": "2026-05-28 09:33:28",
                "endTime": "2026-05-28 09:33:32",  # 4s, alone -> runt
            }
        ]
        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()

        mock_download_processor.add_work.assert_not_called()

    @pytest.mark.asyncio
    async def test_sync_queues_file_with_unparseable_end(
        self, temp_storage, mock_config, mock_camera
    ):
        """A file with an unparseable end time is kept (M1) and queued without
        crashing the main loop (M2) — not dropped as a runt."""
        mock_camera.get_file_list.return_value = [
            {
                "path": "/seg.dav",
                "startTime": "2026-05-28 10:00:00",
                "endTime": "0000-00-00 00:00:00",  # strptime can't parse
            }
        ]
        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()  # must not raise

        mock_download_processor.add_work.assert_called_once()
        queued = mock_download_processor.add_work.call_args[0][0]
        assert queued.file_path.endswith("seg.dav")

    @pytest.mark.asyncio
    async def test_connected_timeframe_filtering(
        self, temp_storage, mock_config, mock_camera
    ):
        """Test that files overlapping with connected timeframes are filtered out."""
        # Mock connected timeframes (camera was connected from 10:00 to 10:10 UTC)
        connected_start = datetime(2023, 1, 1, 10, 0, 0, tzinfo=pytz.utc)
        connected_end = datetime(2023, 1, 1, 10, 10, 0, tzinfo=pytz.utc)
        mock_camera.get_connected_timeframes.return_value = [
            (connected_start, connected_end)
        ]

        # Mock files - timestamps are in local time (America/New_York)
        # For files to overlap with UTC 10:00-10:10, they need to be in local time
        # America/New_York is UTC-5 in January, so local 05:00-05:10 corresponds to UTC 10:00-10:10
        mock_files = [
            {
                "path": "/test_overlapping.dav",
                "startTime": "2023-01-01 05:05:00",  # Local time, converts to UTC 10:05:00 (overlaps)
                "endTime": "2023-01-01 05:15:00",  # Local time, converts to UTC 10:15:00
            },
            {
                "path": "/test_valid.dav",
                "startTime": "2023-01-01 06:00:00",  # Local time, converts to UTC 11:00:00 (after connected time)
                "endTime": "2023-01-01 06:05:00",  # Local time, converts to UTC 11:05:00
            },
        ]
        mock_camera.get_file_list.return_value = mock_files

        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()

        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()

        # Only the non-overlapping file should be queued
        mock_download_processor.add_work.assert_called_once()
        queued_file = mock_download_processor.add_work.call_args[0][0]
        assert "test_valid.dav" in queued_file.file_path

    @pytest.mark.asyncio
    @patch("video_grouper.task_processors.camera_poller.DirectoryState")
    @patch("video_grouper.task_processors.camera_poller.find_group_directory")
    async def test_skip_existing_files(
        self,
        mock_find_group,
        mock_directory_state,
        temp_storage,
        mock_config,
        mock_camera,
    ):
        """Test that existing files are skipped."""
        group_dir = "/test/group"

        # Mock DirectoryState to return existing file
        mock_dir_state_instance = Mock()
        mock_existing_file = Mock()
        mock_existing_file.metadata = {"path": "/test1.dav"}
        mock_dir_state_instance.files = {"/test/group/test1.dav": mock_existing_file}
        mock_directory_state.return_value = mock_dir_state_instance

        # Mock find_group_directory to return our test group
        mock_find_group.return_value = group_dir

        # Mock camera returning the same file
        mock_files = [
            {
                "path": "/test1.dav",
                "startTime": "2023-01-01 10:00:00",
                "endTime": "2023-01-01 10:05:00",
            }
        ]
        mock_camera.get_file_list.return_value = mock_files

        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()

        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()

        # File should not be queued again
        mock_download_processor.add_work.assert_not_called()

    @pytest.mark.asyncio
    async def test_poll_summary_logs_when_all_files_are_runts(
        self, temp_storage, mock_config, mock_camera, caplog
    ):
        """When the camera returns only runts (isolated short recordings),
        nothing is queued, so nothing can settle and the watermark cannot
        advance. The poll-summary log must report all-files-filtered AND a
        warning must fire so future stalls are debuggable. Regression guard
        for the 2026-05-30 tournament incident where the mark stuck at a
        runt's end_time."""
        mock_camera.get_file_list.return_value = [
            {
                "path": "/runt1.dav",
                "startTime": "2026-05-28 09:33:28",
                "endTime": "2026-05-28 09:33:32",  # 4s, alone -> runt
            }
        ]
        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        with caplog.at_level(
            logging.INFO, logger="video_grouper.task_processors.camera_poller"
        ):
            await poller._sync_files_from_camera()

        # Summary line must reflect the 1 runt + 0 of everything else.
        assert any(
            "poll summary -- 1 files seen" in r.message
            and "runt=1" in r.message
            and "new=0" in r.message
            for r in caplog.records
        ), f"missing or wrong poll summary, got: {[r.message for r in caplog.records]}"
        # Warning must fire to flag the watermark-stall risk.
        assert any(
            "none actionable" in r.message and r.levelname == "WARNING"
            for r in caplog.records
        ), "expected none-actionable warning for all-runts case"

    @pytest.mark.asyncio
    async def test_poll_summary_logs_normal_new_file(
        self, temp_storage, mock_config, mock_camera, caplog
    ):
        """A normal poll with one new file emits a summary showing new=1, and
        must NOT advance the watermark.

        This test previously asserted the opposite — that queueing a file
        advanced the mark. That was the 2026-06-15 bug written down as an
        expectation: the mark moved the instant a file was queued, before a
        byte was downloaded, so a download that never completed was never
        queried again. A merely-queued file is not settled.
        """
        mock_camera.get_file_list.return_value = [
            {
                "path": "/normal.dav",
                "startTime": "2026-05-28 14:00:00",
                "endTime": "2026-05-28 14:30:00",
            }
        ]
        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        with caplog.at_level(
            logging.INFO, logger="video_grouper.task_processors.camera_poller"
        ):
            await poller._sync_files_from_camera()

        assert any(
            "poll summary -- 1 files seen" in r.message and "new=1" in r.message
            for r in caplog.records
        )
        assert not any("Watermark advanced to" in r.message for r in caplog.records), (
            "a queued-but-not-downloaded file must not advance the watermark"
        )
        assert await poller._get_latest_processed_time() is None, (
            "watermark must stay unset until the download actually settles"
        )

    def test_find_group_directory_new_group(self, temp_storage):
        """Test finding group directory when creating a new group."""
        file_start_time = datetime(2023, 1, 1, 10, 0, 0)

        group_dir = find_group_directory(file_start_time, temp_storage, [])

        expected_dir = os.path.join(temp_storage, "2023.01.01-10.00.00")
        assert group_dir == expected_dir
        assert os.path.exists(group_dir)

    @patch("video_grouper.task_processors.camera_poller.DirectoryState")
    @patch("os.path.exists")
    def test_find_group_directory_existing_group(
        self, mock_exists, mock_directory_state, temp_storage
    ):
        """Test finding group directory when file fits in existing group."""
        existing_group = os.path.join(temp_storage, "2023.01.01-10.00.00")

        # Mock that the state file exists
        mock_exists.return_value = True

        # Mock DirectoryState to return a file ending at 10:05:00
        mock_dir_state_instance = Mock()
        mock_last_file = Mock()
        mock_last_file.end_time = datetime(2023, 1, 1, 10, 5, 0)
        mock_dir_state_instance.get_last_file.return_value = mock_last_file
        mock_directory_state.return_value = mock_dir_state_instance

        # New file starting within 5 seconds should use same group
        file_start_time = datetime(2023, 1, 1, 10, 5, 3)  # 3 seconds after last file

        group_dir = find_group_directory(
            file_start_time, temp_storage, [existing_group]
        )

        assert group_dir == existing_group

    def test_find_group_directory_gap_too_large(self, temp_storage):
        """Test finding group directory when gap is too large for existing group."""
        # Create existing group
        existing_group = os.path.join(temp_storage, "2023.01.01-10.00.00")
        os.makedirs(existing_group)

        # Create state with a file ending at 10:05:00
        dir_state = DirectoryState(existing_group)
        existing_file = RecordingFile(
            start_time=datetime(2023, 1, 1, 10, 0, 0),
            end_time=datetime(2023, 1, 1, 10, 5, 0),
            file_path=os.path.join(existing_group, "test1.dav"),
            metadata={"path": "/test1.dav"},
        )
        # Use synchronous method for test
        import asyncio

        asyncio.run(dir_state.add_file(existing_file.file_path, existing_file))

        # New file starting more than 5 seconds later should create new group
        file_start_time = datetime(2023, 1, 1, 10, 5, 30)  # 30 seconds after last file

        group_dir = find_group_directory(
            file_start_time, temp_storage, [existing_group]
        )

        expected_new_dir = os.path.join(temp_storage, "2023.01.01-10.05.30")
        assert group_dir == expected_new_dir
        assert os.path.exists(group_dir)

    @pytest.mark.asyncio
    async def test_filter_file_within_connected_timeframe_poller(
        self, temp_storage, mock_config, mock_camera
    ):
        """Test that files completely within a connected timeframe are filtered out."""
        connected_start = datetime(2023, 1, 1, 10, 0, tzinfo=pytz.utc)
        connected_end = datetime(2023, 1, 1, 10, 10, tzinfo=pytz.utc)
        mock_camera.get_connected_timeframes.return_value = [
            (connected_start, connected_end)
        ]

        # File completely within connected timeframe
        # Local time 05:01-05:05 converts to UTC 10:01-10:05 (within 10:00-10:10)
        mock_files = [
            {
                "path": "/test_within.dav",
                "startTime": "2023-01-01 05:01:00",  # Local time, converts to UTC 10:01:00
                "endTime": "2023-01-01 05:05:00",  # Local time, converts to UTC 10:05:00
            }
        ]
        mock_camera.get_file_list.return_value = mock_files

        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()

        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()

        mock_download_processor.add_work.assert_not_called()

    @pytest.mark.asyncio
    async def test_filter_file_containing_connected_timeframe_poller(
        self, temp_storage, mock_config, mock_camera
    ):
        """Test that files containing a connected timeframe are filtered out."""
        connected_start = datetime(2023, 1, 1, 10, 0, tzinfo=pytz.utc)
        connected_end = datetime(2023, 1, 1, 10, 10, tzinfo=pytz.utc)
        mock_camera.get_connected_timeframes.return_value = [
            (connected_start, connected_end)
        ]

        # File containing the connected timeframe
        # Local time 04:00-06:00 converts to UTC 09:00-11:00 (contains 10:00-10:10)
        mock_files = [
            {
                "path": "/test_containing.dav",
                "startTime": "2023-01-01 04:00:00",  # Local time, converts to UTC 09:00:00
                "endTime": "2023-01-01 06:00:00",  # Local time, converts to UTC 11:00:00
            }
        ]
        mock_camera.get_file_list.return_value = mock_files

        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()

        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()

        mock_download_processor.add_work.assert_not_called()

    @patch("video_grouper.task_processors.camera_poller.DirectoryState")
    @patch("os.path.exists")
    def test_find_group_directory_boundary_5s_joins_group(
        self, mock_exists, mock_directory_state, temp_storage
    ):
        """Test that a file exactly 5 seconds after last file joins the same group."""
        existing_group = os.path.join(temp_storage, "2023.01.01-10.00.00")

        mock_exists.return_value = True

        mock_dir_state_instance = Mock()
        mock_last_file = Mock()
        mock_last_file.end_time = datetime(2023, 1, 1, 10, 5, 0)
        mock_dir_state_instance.get_last_file.return_value = mock_last_file
        mock_directory_state.return_value = mock_dir_state_instance

        # File starting exactly 5 seconds after last file should join group
        file_start_time = datetime(2023, 1, 1, 10, 5, 5)

        group_dir = find_group_directory(
            file_start_time, temp_storage, [existing_group]
        )

        assert group_dir == existing_group

    def test_find_group_directory_boundary_6s_creates_new_group(self, temp_storage):
        """Test that a file 6 seconds after last file creates a new group."""
        existing_group = os.path.join(temp_storage, "2023.01.01-10.00.00")
        os.makedirs(existing_group)

        dir_state = DirectoryState(existing_group)
        existing_file = RecordingFile(
            start_time=datetime(2023, 1, 1, 10, 0, 0),
            end_time=datetime(2023, 1, 1, 10, 5, 0),
            file_path=os.path.join(existing_group, "test1.dav"),
            metadata={"path": "/test1.dav"},
        )
        import asyncio

        asyncio.run(dir_state.add_file(existing_file.file_path, existing_file))

        # File starting 6 seconds after last file should create new group
        file_start_time = datetime(2023, 1, 1, 10, 5, 6)

        group_dir = find_group_directory(
            file_start_time, temp_storage, [existing_group]
        )

        expected_new_dir = os.path.join(temp_storage, "2023.01.01-10.05.06")
        assert group_dir == expected_new_dir
        assert os.path.exists(group_dir)


class TestHomeRecordingDeletion:
    """Tests for deleting home recordings from the camera with user confirmation."""

    def _setup_home_files(self, mock_camera):
        """Set up connected timeframe and home/field files on mock camera."""
        connected_start = datetime(2023, 1, 1, 10, 0, 0, tzinfo=pytz.utc)
        connected_end = datetime(2023, 1, 1, 10, 10, 0, tzinfo=pytz.utc)
        mock_camera.get_connected_timeframes.return_value = [
            (connected_start, connected_end)
        ]
        mock_camera.get_file_list.return_value = [
            {
                "path": "/home_clip.dav",
                "startTime": "2023-01-01 05:05:00",
                "endTime": "2023-01-01 05:08:00",
            },
            {
                "path": "/field_clip.dav",
                "startTime": "2023-01-01 06:00:00",
                "endTime": "2023-01-01 06:05:00",
            },
        ]

    def _approve_cleanup(self, poller):
        """Write an approved cleanup state file."""
        import json

        state = {"files": [{"path": "/home_clip.dav"}], "approved": True}
        with open(poller._cleanup_state_path, "w") as f:
            json.dump(state, f)

    @pytest.mark.asyncio
    async def test_no_deletion_when_not_approved(
        self, temp_storage, mock_config, mock_camera
    ):
        """Files are not deleted when cleanup state exists but not approved."""
        import json

        self._setup_home_files(mock_camera)

        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()
        poller = _make_poller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )
        # Write state with approved=False (user hasn't responded yet)
        state = {"files": [{"path": "/home_clip.dav"}], "approved": False}
        with open(poller._cleanup_state_path, "w") as f:
            json.dump(state, f)

        await poller._sync_files_from_camera()

        mock_camera.delete_files.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_deletion_when_no_home_files(
        self, temp_storage, mock_config, mock_camera
    ):
        """delete_files is not called when no files overlap connected timeframes."""
        mock_camera.get_connected_timeframes.return_value = []
        mock_camera.get_file_list.return_value = [
            {
                "path": "/field_clip.dav",
                "startTime": "2023-01-01 06:00:00",
                "endTime": "2023-01-01 06:05:00",
            },
        ]

        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()
        poller = _make_poller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )

        await poller._sync_files_from_camera()

        mock_camera.delete_files.assert_not_called()

    @pytest.mark.asyncio
    async def test_deletion_failure_does_not_block_processing(
        self, temp_storage, mock_config, mock_camera
    ):
        """delete_files raising an exception does not prevent file sync."""
        self._setup_home_files(mock_camera)
        mock_camera.delete_files.side_effect = Exception("API error")

        mock_download_processor = Mock()
        mock_download_processor.add_work = AsyncMock()
        poller = _make_poller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )
        self._approve_cleanup(poller)

        await poller._sync_files_from_camera()

        # Field clip should still be processed despite delete failure
        mock_download_processor.add_work.assert_called_once()
        queued_file = mock_download_processor.add_work.call_args[0][0]
        assert "field_clip.dav" in queued_file.file_path

    @pytest.mark.asyncio
    async def test_cleanup_state_cleared_on_disconnect(
        self, temp_storage, mock_config, mock_camera
    ):
        """Cleanup state file is removed when camera disconnects."""
        import json

        poller = _make_poller(temp_storage, mock_config, mock_camera)
        # Write a state file
        with open(poller._cleanup_state_path, "w") as f:
            json.dump({"files": [{"path": "/x.dav"}], "approved": False}, f)

        # Camera disconnects
        mock_camera.check_availability.return_value = False
        await poller.discover_work()

        assert not Path(poller._cleanup_state_path).exists()

    @pytest.mark.asyncio
    async def test_handle_ntfy_response_yes_sets_approved(
        self, temp_storage, mock_config, mock_camera
    ):
        """NTFY 'yes' response sets approved=True in state file."""
        import json

        poller = _make_poller(temp_storage, mock_config, mock_camera)
        mock_ntfy = Mock()
        mock_ntfy.unregister_response_handler = Mock()
        poller.ntfy_service = mock_ntfy

        # Write initial state
        with open(poller._cleanup_state_path, "w") as f:
            json.dump({"files": [{"path": "/x.dav"}], "approved": False}, f)

        await poller._handle_deletion_response("yes, delete home recordings")

        with open(poller._cleanup_state_path) as f:
            state = json.load(f)
        assert state["approved"] is True

    @pytest.mark.asyncio
    async def test_handle_ntfy_response_no_clears_state(
        self, temp_storage, mock_config, mock_camera
    ):
        """NTFY 'no' response clears the cleanup state file."""
        import json

        poller = _make_poller(temp_storage, mock_config, mock_camera)
        mock_ntfy = Mock()
        mock_ntfy.unregister_response_handler = Mock()
        poller.ntfy_service = mock_ntfy

        # Write initial state
        with open(poller._cleanup_state_path, "w") as f:
            json.dump({"files": [{"path": "/x.dav"}], "approved": False}, f)

        await poller._handle_deletion_response("no, keep home recordings")

        assert not Path(poller._cleanup_state_path).exists()


class TestUnplugNotification:
    """Tests for unplug-notification-on-downloads-complete feature."""

    @pytest.mark.asyncio
    async def test_notification_sent_when_downloads_complete(
        self, temp_storage, mock_config, mock_camera
    ):
        """Notification sent when camera connected, no new files, download queue empty."""
        mock_config.ntfy.enabled = True

        # Simulate: first poll finds files, second poll finds none. The first
        # poll's queue is idle, so the reconcile pass also queries the camera
        # (returns []); the second poll's reconcile is rate-limited, so its
        # sync needs one more []. Use a function so any extra call returns [].
        _responses = iter(
            [
                [
                    {
                        "path": "/test1.dav",
                        "startTime": "2023-01-01 10:00:00",
                        "endTime": "2023-01-01 10:05:00",
                    }
                ],
            ]
        )

        async def _get_file_list(*_a, **_k):
            return next(_responses, [])

        mock_camera.get_file_list.side_effect = _get_file_list
        mock_download_processor = Mock()
        mock_download_processor.get_queue_size = Mock(return_value=0)
        mock_download_processor._in_progress_item = None
        mock_download_processor.add_work = AsyncMock()

        poller = _make_poller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )
        poller.ntfy_service = Mock()
        poller.ntfy_service.send_notification = AsyncMock(return_value=True)

        # First poll finds files -> no notification
        await poller.discover_work()
        poller.ntfy_service.send_notification.assert_not_called()

        # Second poll finds no files, queue empty -> notification sent
        await poller.discover_work()
        poller.ntfy_service.send_notification.assert_called_once()
        call_kwargs = poller.ntfy_service.send_notification.call_args[1]
        assert "Downloads Complete" in call_kwargs["title"]

    @pytest.mark.asyncio
    async def test_notification_not_sent_when_queue_has_items(
        self, temp_storage, mock_config, mock_camera
    ):
        """No notification when download queue still has items."""
        mock_config.ntfy.enabled = True
        mock_download_processor = Mock()
        mock_download_processor.get_queue_size = Mock(return_value=2)
        mock_download_processor._in_progress_item = None
        mock_download_processor.add_work = AsyncMock()

        poller = _make_poller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )
        poller.ntfy_service = Mock()
        poller.ntfy_service.send_notification = AsyncMock(return_value=True)
        poller._last_poll_found_files = False

        await poller.discover_work()
        poller.ntfy_service.send_notification.assert_not_called()

    @pytest.mark.asyncio
    async def test_notification_not_sent_when_item_in_progress(
        self, temp_storage, mock_config, mock_camera
    ):
        """No notification when a download is currently in progress."""
        mock_config.ntfy.enabled = True
        mock_download_processor = Mock()
        mock_download_processor.get_queue_size = Mock(return_value=0)
        mock_download_processor._in_progress_item = Mock()  # something in progress
        mock_download_processor.add_work = AsyncMock()

        poller = _make_poller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )
        poller.ntfy_service = Mock()
        poller.ntfy_service.send_notification = AsyncMock(return_value=True)
        poller._last_poll_found_files = False

        await poller.discover_work()
        poller.ntfy_service.send_notification.assert_not_called()

    @pytest.mark.asyncio
    async def test_notification_not_sent_when_files_still_being_found(
        self, temp_storage, mock_config, mock_camera
    ):
        """No notification when the last poll found files."""
        mock_config.ntfy.enabled = True
        mock_camera.get_file_list.return_value = [
            {
                "path": "/test1.dav",
                "startTime": "2023-01-01 10:00:00",
                "endTime": "2023-01-01 10:05:00",
            }
        ]
        mock_download_processor = Mock()
        mock_download_processor.get_queue_size = Mock(return_value=0)
        mock_download_processor._in_progress_item = None
        mock_download_processor.add_work = AsyncMock()

        poller = _make_poller(
            temp_storage, mock_config, mock_camera, mock_download_processor
        )
        poller.ntfy_service = Mock()
        poller.ntfy_service.send_notification = AsyncMock(return_value=True)

        await poller.discover_work()
        poller.ntfy_service.send_notification.assert_not_called()

    @pytest.mark.asyncio
    async def test_notification_sent_only_once(
        self, temp_storage, mock_config, mock_camera
    ):
        """Notification is only sent once per connection session."""
        mock_config.ntfy.enabled = True
        poller = _make_poller(temp_storage, mock_config, mock_camera)
        poller.ntfy_service = Mock()
        poller.ntfy_service.send_notification = AsyncMock(return_value=True)
        poller._last_poll_found_files = False

        await poller.discover_work()
        await poller.discover_work()
        await poller.discover_work()
        poller.ntfy_service.send_notification.assert_called_once()

    @pytest.mark.asyncio
    async def test_notification_not_sent_when_camera_disconnected(
        self, temp_storage, mock_config, mock_camera
    ):
        """No notification when camera is not connected."""
        mock_config.ntfy.enabled = True
        mock_camera.is_connected = False
        mock_camera.check_availability.return_value = False

        poller = _make_poller(temp_storage, mock_config, mock_camera)
        poller.ntfy_service = Mock()
        poller.ntfy_service.send_notification = AsyncMock(return_value=True)
        poller._last_poll_found_files = False

        await poller.discover_work()
        poller.ntfy_service.send_notification.assert_not_called()

    @pytest.mark.asyncio
    async def test_notification_not_sent_when_disabled(
        self, temp_storage, mock_config, mock_camera
    ):
        """No notification when unplug_notification is False."""
        mock_config.ntfy.unplug_notification = False
        poller = _make_poller(temp_storage, mock_config, mock_camera)
        poller.ntfy_service = Mock()
        poller.ntfy_service.send_notification = AsyncMock(return_value=True)
        poller._last_poll_found_files = False

        await poller.discover_work()
        poller.ntfy_service.send_notification.assert_not_called()

    @pytest.mark.asyncio
    async def test_notification_not_sent_when_no_ntfy_service(
        self, temp_storage, mock_config, mock_camera
    ):
        """No error when ntfy_service is None."""
        mock_config.ntfy.enabled = True
        poller = _make_poller(temp_storage, mock_config, mock_camera)
        poller._last_poll_found_files = False

        # Should not raise
        await poller.discover_work()
        assert poller._unplug_notified is True

    @pytest.mark.asyncio
    async def test_notification_resets_on_reconnect(
        self, temp_storage, mock_config, mock_camera
    ):
        """Notification flag resets after disconnect so it fires again on reconnect."""
        mock_config.ntfy.enabled = True
        poller = _make_poller(temp_storage, mock_config, mock_camera)
        poller.ntfy_service = Mock()
        poller.ntfy_service.send_notification = AsyncMock(return_value=True)
        poller._last_poll_found_files = False

        # First session: notification sent
        await poller.discover_work()
        assert poller.ntfy_service.send_notification.call_count == 1

        # Disconnect
        mock_camera.check_availability.return_value = False
        mock_camera.is_connected = False
        await poller.discover_work()

        # Reconnect with no files
        mock_camera.check_availability.return_value = True
        mock_camera.is_connected = True
        # First poll after reconnect: _last_poll_found_files resets to True on disconnect
        await poller.discover_work()
        # _last_poll_found_files is now False (no files found)
        await poller.discover_work()
        assert poller.ntfy_service.send_notification.call_count == 2


# ── Isolated-runt detection ──────────────────────────────────────────

_RUNT_DAY = "2026-05-28"


def _rec(path, start_hms, end_hms):
    """Build a camera file-list entry on a fixed day from HH:MM:SS strings."""
    return {
        "path": path,
        "startTime": f"{_RUNT_DAY} {start_hms}",
        "endTime": f"{_RUNT_DAY} {end_hms}",
    }


class TestRuntDetection:
    """_identify_runt_recordings: drop only *isolated* short/aborted files."""

    def test_normal_long_file_kept(self):
        files = [_rec("/mnt/sda/a.mp4", "10:00:00", "10:05:00")]
        assert _identify_runt_recordings(files, []) == set()

    def test_isolated_short_file_skipped(self):
        files = [_rec("/mnt/sda/runt.mp4", "09:33:28", "09:33:32")]  # 4s, alone
        assert _identify_runt_recordings(files, []) == {"/mnt/sda/runt.mp4"}

    def test_isolated_aborted_zero_end_skipped(self):
        # 000000 end time parses to midnight (< start) -> aborted. (prod case)
        files = [_rec("/mnt/sda/runt.mp4", "09:33:28", "00:00:00")]
        assert _identify_runt_recordings(files, []) == {"/mnt/sda/runt.mp4"}

    def test_isolated_unparseable_end_kept(self):
        # Unparseable end -> unknown duration -> NOT treated as short, so it is
        # kept even when isolated (fail toward keeping; could be a still-open
        # game segment). The common aborted stub has a *parseable* zero end
        # (test_isolated_aborted_zero_end_skipped) and is still dropped.
        files = [
            {
                "path": "/mnt/sda/maybe_long.mp4",
                "startTime": f"{_RUNT_DAY} 09:33:28",
                "endTime": "0000-00-00 00:00:00",  # strptime can't parse
            }
        ]
        assert _identify_runt_recordings(files, []) == set()

    def test_short_tail_after_long_segment_kept(self):
        """A short power-off tail contiguous with a real game is preserved."""
        files = [
            _rec("/mnt/sda/seg1.mp4", "10:00:00", "10:05:00"),  # long game seg
            _rec("/mnt/sda/tail.mp4", "10:05:02", "10:05:06"),  # 4s, 2s later
        ]
        assert _identify_runt_recordings(files, []) == set()

    def test_short_aborted_tail_kept(self):
        """Power cut mid-segment: tail is aborted but contiguous -> kept."""
        files = [
            _rec("/mnt/sda/seg1.mp4", "10:00:00", "10:05:00"),
            _rec("/mnt/sda/tail.mp4", "10:05:01", "00:00:00"),  # aborted, 1s later
        ]
        assert _identify_runt_recordings(files, []) == set()

    def test_stub_far_from_game_in_same_batch_skipped(self):
        files = [
            _rec("/mnt/sda/seg1.mp4", "10:00:00", "10:05:00"),  # long game seg
            _rec("/mnt/sda/stub.mp4", "14:00:00", "14:00:04"),  # 4s, hours later
        ]
        assert _identify_runt_recordings(files, []) == {"/mnt/sda/stub.mp4"}

    def test_full_length_isolated_first_segment_kept(self):
        # A long first segment is not short, so it's never a runt candidate.
        files = [_rec("/mnt/sda/first.mp4", "10:00:00", "10:10:00")]
        assert _identify_runt_recordings(files, []) == set()

    def test_short_file_adjacent_to_persisted_group_kept(self):
        """No in-batch neighbor, but adjacent to a group grouped in a prior poll."""
        files = [_rec("/mnt/sda/tail.mp4", "10:05:03", "00:00:00")]  # aborted, lone
        with patch(
            "video_grouper.task_processors.camera_poller.find_existing_group_for",
            return_value="/storage/2026.05.28-10.00.00",
        ):
            assert _identify_runt_recordings(files, ["/storage/x"]) == set()


def _idle_download_processor():
    """A download processor mock that reports an idle queue (reconcile fires)."""
    dp = Mock()
    dp.add_work = AsyncMock()
    dp.get_queue_size = Mock(return_value=0)
    dp._in_progress_item = None
    return dp


class TestReconciliationPass:
    """The reconcile pass re-queues camera files missing/incomplete on disk,
    regardless of the high-water mark or whether they're known in state."""

    @pytest.mark.asyncio
    async def test_old_missing_game_requeued_by_reconcile(
        self, temp_storage, mock_config, mock_camera, mock_file_system
    ):
        """A game older than max_lookback_hours, missing on disk, is re-queued
        by the reconcile pass even though the incremental sync would never
        look back that far. Regression guard for the 2026-06-15 loss."""
        old_file = {
            "path": "/old_game.dav",
            # ~10 days ago: far outside the 48h incremental lookback window.
            "startTime": (datetime.now() - timedelta(days=10)).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "endTime": (
                datetime.now() - timedelta(days=10) + timedelta(minutes=30)
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "size": 5_000_000,
        }

        # The local .mp4 is MISSING on disk. os.path.exists is globally mocked
        # True by the autouse fixture, so return False for the .dav local path
        # while keeping every other path (state.json, dirs) as-is.
        def _exists(path):
            return not str(path).endswith("old_game.dav")

        mock_file_system["exists"].side_effect = _exists

        # Incremental sync returns nothing (HWM is recent); reconcile returns
        # the old file. get_file_list is called by both passes.
        mock_camera.get_file_list = AsyncMock(side_effect=[[], [old_file]])

        dp = _idle_download_processor()
        poller = CameraPoller(temp_storage, mock_config, mock_camera, dp)

        await poller.discover_work()

        dp.add_work.assert_called_once()
        queued = dp.add_work.call_args[0][0]
        assert queued.file_path.endswith("old_game.dav")

    @pytest.mark.asyncio
    @patch("video_grouper.task_processors.camera_poller.DirectoryState")
    @patch("video_grouper.task_processors.camera_poller.find_group_directory")
    @patch("video_grouper.task_processors.camera_poller._identify_runt_recordings")
    async def test_file_present_at_correct_size_not_requeued(
        self,
        mock_runts,
        mock_find_group,
        mock_dir_state_cls,
        temp_storage,
        mock_config,
        mock_camera,
        mock_file_system,
    ):
        """A file already on disk at the camera-reported size is NOT re-queued
        by the reconcile pass."""
        mock_runts.return_value = set()
        mock_find_group.return_value = os.path.join(temp_storage, "2026.06.18-10.00.00")
        size = 4_000_000
        cam_file = {
            "path": "/present.dav",
            "startTime": (datetime.now() - timedelta(days=5)).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "endTime": (
                datetime.now() - timedelta(days=5) + timedelta(minutes=20)
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "size": size,
        }

        # File present on disk at the exact camera-reported size.
        mock_file_system["exists"].return_value = True
        mock_file_system["getsize"].return_value = size

        # No prior state entry for the file.
        ds = Mock()
        ds.get_file_by_path = Mock(return_value=None)
        mock_dir_state_cls.return_value = ds

        mock_camera.get_file_list = AsyncMock(side_effect=[[], [cam_file]])

        dp = _idle_download_processor()
        poller = CameraPoller(temp_storage, mock_config, mock_camera, dp)

        await poller.discover_work()

        dp.add_work.assert_not_called()

    @pytest.mark.asyncio
    @patch("video_grouper.task_processors.camera_poller.DirectoryState")
    @patch("video_grouper.task_processors.camera_poller.find_group_directory")
    @patch("video_grouper.task_processors.camera_poller._identify_runt_recordings")
    async def test_known_in_state_but_short_on_disk_requeued(
        self,
        mock_runts,
        mock_find_group,
        mock_dir_state_cls,
        temp_storage,
        mock_config,
        mock_camera,
        mock_file_system,
    ):
        """A file already known in state but SHORT on disk (partial download)
        is re-queued — 'known in state' is not treated as 'done'."""
        mock_runts.return_value = set()
        mock_find_group.return_value = os.path.join(temp_storage, "2026.06.19-10.00.00")
        size = 6_000_000
        cam_file = {
            "path": "/partial.dav",
            "startTime": (datetime.now() - timedelta(days=4)).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "endTime": (
                datetime.now() - timedelta(days=4) + timedelta(minutes=15)
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "size": size,
        }

        # File present but only HALF the expected size on disk -> incomplete.
        mock_file_system["exists"].return_value = True
        mock_file_system["getsize"].return_value = size // 2

        # Known in state as 'pending' (not a terminal "have the bytes" state).
        known = RecordingFile(
            start_time=datetime.now() - timedelta(days=4),
            end_time=datetime.now() - timedelta(days=4) + timedelta(minutes=15),
            file_path=os.path.join(mock_find_group.return_value, "partial.dav"),
            status="pending",
            metadata={"path": "/partial.dav", "size": size},
        )
        ds = Mock()
        ds.get_file_by_path = Mock(return_value=known)
        ds.add_file = AsyncMock()
        mock_dir_state_cls.return_value = ds

        mock_camera.get_file_list = AsyncMock(side_effect=[[], [cam_file]])

        dp = _idle_download_processor()
        poller = CameraPoller(temp_storage, mock_config, mock_camera, dp)

        await poller.discover_work()

        dp.add_work.assert_called_once()
        queued = dp.add_work.call_args[0][0]
        assert queued.file_path.endswith("partial.dav")

    @pytest.mark.asyncio
    async def test_reconcile_skipped_when_queue_busy(
        self, temp_storage, mock_config, mock_camera
    ):
        """Reconcile does not run while the download queue is busy."""
        mock_camera.get_file_list = AsyncMock(return_value=[])

        dp = Mock()
        dp.add_work = AsyncMock()
        dp.get_queue_size = Mock(return_value=3)  # busy
        dp._in_progress_item = None

        poller = CameraPoller(temp_storage, mock_config, mock_camera, dp)
        await poller.discover_work()

        # Only the incremental sync should have queried the camera.
        assert mock_camera.get_file_list.await_count == 1

    @pytest.mark.asyncio
    async def test_reconcile_rate_limited(self, temp_storage, mock_config, mock_camera):
        """A second idle poll within the min interval does not re-run reconcile."""
        mock_camera.get_file_list = AsyncMock(return_value=[])

        dp = _idle_download_processor()
        poller = CameraPoller(temp_storage, mock_config, mock_camera, dp)

        await poller.discover_work()  # sync + reconcile (2 calls)
        first_count = mock_camera.get_file_list.await_count
        assert first_count == 2

        await poller.discover_work()  # sync only; reconcile rate-limited
        assert mock_camera.get_file_list.await_count == first_count + 1


class TestOpenConnectedSession:
    """An open-ended (never-closed) connected session must not blanket-skip
    historical recordings as home footage."""

    @pytest.mark.asyncio
    async def test_stale_open_session_does_not_skip_recent_game(
        self, temp_storage, mock_config, mock_camera
    ):
        """A connected session that opened long ago and never closed must not
        skip a game recorded days later."""
        # Open connect event 30 days ago, no matching disconnect: an open
        # session that a forward-to-now bound would stretch over everything.
        stale_connect = datetime.now(pytz.utc) - timedelta(days=30)
        mock_camera.get_connected_timeframes.return_value = [(stale_connect, None)]

        # A real game recorded yesterday (local time).
        game_start = datetime.now() - timedelta(days=1)
        mock_camera.get_file_list.return_value = [
            {
                "path": "/real_game.dav",
                "startTime": game_start.strftime("%Y-%m-%d %H:%M:%S"),
                "endTime": (game_start + timedelta(minutes=30)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }
        ]

        dp = Mock()
        dp.add_work = AsyncMock()
        dp.get_queue_size = Mock(return_value=1)  # keep reconcile from firing
        dp._in_progress_item = None

        poller = CameraPoller(temp_storage, mock_config, mock_camera, dp)
        await poller._sync_files_from_camera()

        dp.add_work.assert_called_once()
        queued = dp.add_work.call_args[0][0]
        assert queued.file_path.endswith("real_game.dav")


class TestReolinkOpenSessionHorizon:
    """ReolinkCamera.get_connected_timeframes bounds an open session."""

    def _make_reolink(self, temp_storage, events):
        from video_grouper.cameras.reolink import ReolinkCamera
        from video_grouper.utils.config import CameraConfig

        cam = ReolinkCamera(
            CameraConfig(
                name="reo",
                type="reolink",
                device_ip="127.0.0.1",
                username="u",
                password="p",
            ),
            temp_storage,
        )
        cam._connection_events = events
        return cam

    def test_stale_open_session_bounded_not_ongoing(self, temp_storage):
        """An open session whose horizon is already in the past is reported
        as a closed [start, horizon] window, not ongoing (end is not None)."""
        stale = (datetime.now(pytz.utc) - timedelta(days=30)).isoformat()
        cam = self._make_reolink(
            temp_storage,
            [{"event_datetime": stale, "event_type": "connected", "message": ""}],
        )
        frames = cam.get_connected_timeframes()
        assert len(frames) == 1
        start, end = frames[0]
        assert end is not None  # bounded, not ongoing
        expected = start + timedelta(hours=cam.OPEN_CONNECTED_SESSION_HORIZON_HOURS)
        assert end == expected

    def test_recent_open_session_still_ongoing(self, temp_storage):
        """A session that opened just now is still reported as ongoing so a
        genuinely-current home recording is still filtered."""
        recent = datetime.now(pytz.utc).isoformat()
        cam = self._make_reolink(
            temp_storage,
            [{"event_datetime": recent, "event_type": "connected", "message": ""}],
        )
        frames = cam.get_connected_timeframes()
        assert len(frames) == 1
        _, end = frames[0]
        assert end is None  # still ongoing


class TestAtomicStateWrites:
    """camera_state.json writes are atomic (temp + os.replace) and never leave
    a truncated/empty file the reader can catch."""

    @pytest.mark.asyncio
    async def test_update_latest_processed_time_uses_atomic_replace(
        self, temp_storage, mock_config, mock_camera
    ):
        """_update_latest_processed_time writes via os.replace (atomic)."""
        poller = _make_poller(temp_storage, mock_config, mock_camera)
        ts = datetime(2026, 6, 15, 14, 30, 0)

        # Capture the real os.replace BEFORE patching: patching reolink/poller
        # os.replace patches it on the shared os module, so wrap the real one.
        real_replace = os.replace
        with patch(
            "video_grouper.task_processors.camera_poller.os.replace",
            wraps=real_replace,
        ) as mock_replace:
            await poller._update_latest_processed_time(ts)
            # Wrote via a temp file then os.replace (atomic), not a direct
            # truncating open() of the live file.
            assert mock_replace.called
            tmp_arg, dest_arg = mock_replace.call_args[0]
            assert str(tmp_arg).endswith(".tmp")
            assert str(dest_arg).endswith("camera_state.json")

        # Value round-trips back through the reader.
        got = await poller._get_latest_processed_time()
        assert got == ts

    @pytest.mark.asyncio
    async def test_update_preserves_other_camera_fields(
        self, temp_storage, mock_config, mock_camera
    ):
        """Writing the HWM read-merges, preserving connection_events written by
        the camera's own _save_state into the same file."""
        import json

        state_path = os.path.join(temp_storage, "camera_state.json")
        with open(state_path, "w") as f:
            json.dump(
                {"default": {"connection_events": [{"x": 1}], "is_connected": True}},
                f,
            )

        poller = _make_poller(temp_storage, mock_config, mock_camera)
        await poller._update_latest_processed_time(datetime(2026, 6, 15, 12, 0, 0))

        with open(state_path) as f:
            state = json.load(f)
        assert state["default"]["connection_events"] == [{"x": 1}]
        assert state["default"]["is_connected"] is True
        assert state["default"]["latest_video_time"] == "2026-06-15 12:00:00"

    def test_reolink_save_state_atomic_and_merges_hwm(self, temp_storage):
        """ReolinkCamera._save_state writes atomically and preserves a HWM
        field written by the poller into the same camera entry."""
        import json

        from video_grouper.cameras.reolink import ReolinkCamera
        from video_grouper.utils.config import CameraConfig

        state_path = os.path.join(temp_storage, "camera_state.json")
        # Poller wrote a HWM first.
        with open(state_path, "w") as f:
            json.dump({"reo": {"latest_video_time": "2026-06-15 10:00:00"}}, f)

        cam = ReolinkCamera(
            CameraConfig(
                name="reo",
                type="reolink",
                device_ip="127.0.0.1",
                username="u",
                password="p",
            ),
            temp_storage,
        )
        cam._connection_events = [
            {"event_datetime": "2026-06-15T09:00:00", "event_type": "connected"}
        ]
        cam._is_connected = True

        real_replace = os.replace
        with patch(
            "video_grouper.cameras.reolink.os.replace", wraps=real_replace
        ) as mock_replace:
            cam._save_state()
            assert mock_replace.called

        with open(state_path) as f:
            state = json.load(f)
        # HWM preserved by the read-merge.
        assert state["reo"]["latest_video_time"] == "2026-06-15 10:00:00"
        assert state["reo"]["is_connected"] is True
        assert state["reo"]["connection_events"]


class TestCompletionWatermark:
    """The watermark is the single date that decides what to download.

    It means "every recording at or before this is settled", so it may only
    advance over a contiguous prefix of settled recordings, and it is
    monotonic. Those two properties are what let the poller stop asking the
    local disk whether it still holds the bytes — which is the question
    archiving deliberately makes unanswerable.
    """

    async def _write_group(self, storage, name, files):
        """Create a group dir with state.json holding (basename, end, status).

        Uses Path.mkdir, not os.makedirs — conftest's autouse mock_file_system
        patches os.makedirs to a no-op, so the directory would never appear and
        DirectoryState's FileLock would fail to create its lock file.
        """
        group_dir = os.path.join(storage, name)
        Path(group_dir).mkdir(parents=True, exist_ok=True)
        dir_state = DirectoryState(group_dir)
        for basename, end_time, status in files:
            path = os.path.join(group_dir, basename)
            await dir_state.add_file(
                path,
                RecordingFile(
                    start_time=end_time - timedelta(minutes=30),
                    end_time=end_time,
                    file_path=path,
                    status=status,
                ),
            )
        return group_dir

    @pytest.mark.asyncio
    async def test_watermark_stops_at_first_unsettled_recording(
        self, temp_storage, mock_config, mock_camera
    ):
        """Contiguous prefix only: a settled recording AFTER an unsettled one
        must not drag the watermark past the gap, or the unfinished download
        in between is never queried again."""
        base = datetime(2026, 7, 1, 10, 0, 0)
        await self._write_group(
            temp_storage,
            "2026.07.01-10.00.00",
            [
                ("a.dav", base, "complete"),
                ("b.dav", base + timedelta(hours=1), "download_failed"),
                ("c.dav", base + timedelta(hours=2), "complete"),
            ],
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._advance_completion_watermark()

        assert await poller._get_latest_processed_time() == base, (
            "watermark must stop at the unsettled b.dav, not jump to c.dav"
        )

    @pytest.mark.asyncio
    async def test_watermark_does_not_regress_when_games_are_archived(
        self, temp_storage, mock_config, mock_camera
    ):
        """The bug that started this work.

        Archiving deletes the whole group directory — videos AND the per-group
        state.json that recorded "we handled this". If the watermark were
        re-derived from what remains on local disk it would collapse to None,
        read as a fresh install, and re-download every archived game. The
        stored value is a floor.
        """
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )
        archived_through = datetime(2026, 7, 12, 10, 35, 15)
        await poller._update_latest_processed_time(archived_through)

        # Archive ran: every group directory is gone from local storage.
        assert not [
            d
            for d in os.listdir(temp_storage)
            if os.path.isdir(os.path.join(temp_storage, d))
        ]

        await poller._advance_completion_watermark()

        assert await poller._get_latest_processed_time() == archived_through

    @pytest.mark.asyncio
    async def test_archived_game_is_not_rediscovered(
        self, temp_storage, mock_config, mock_camera
    ):
        """End-to-end: a published game still on the camera, archived off local
        disk, behind the watermark — must not be re-downloaded."""
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )
        await poller._update_latest_processed_time(datetime(2026, 7, 12, 10, 35, 15))

        mock_camera.get_file_list = AsyncMock(
            return_value=[
                {
                    "path": "/archived_game.dav",
                    "startTime": "2026-07-12 10:00:00",
                    "endTime": "2026-07-12 10:35:15",
                    "size": 5_000_000,
                }
            ]
        )
        await poller._sync_files_from_camera()

        poller.download_processor.add_work.assert_not_called()

    @pytest.mark.asyncio
    async def test_first_run_scans_a_year_and_later_runs_start_at_watermark(
        self, temp_storage, mock_config, mock_camera
    ):
        """No watermark => scan the whole card. With one => start there, with
        no lookback clamp skipping it forward."""
        mock_camera.get_file_list = AsyncMock(return_value=[])
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._sync_files_from_camera()
        first_start = mock_camera.get_file_list.call_args.kwargs["start_time"]
        assert (datetime.now() - first_start).days >= 364

        watermark = datetime.now() - timedelta(days=25)
        await poller._update_latest_processed_time(watermark)
        await poller._sync_files_from_camera()
        resumed = mock_camera.get_file_list.call_args.kwargs["start_time"]

        # Seconds-resolution round-trip through camera_state.json.
        assert abs((resumed - watermark).total_seconds()) <= 1, (
            "a 25-day-old watermark must be honoured, not clamped forward"
        )

    @pytest.mark.asyncio
    async def test_abandoned_download_stops_blocking_the_watermark(
        self, temp_storage, mock_config, mock_camera
    ):
        """A recording the camera no longer has would otherwise pin the
        watermark — and every later game with it — forever."""
        base = datetime(2026, 7, 1, 10, 0, 0)
        group = await self._write_group(
            temp_storage,
            "2026.07.01-10.00.00",
            [
                ("gone.dav", base, "download_failed"),
                ("later.dav", base + timedelta(hours=2), "complete"),
            ],
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._advance_completion_watermark()
        assert await poller._get_latest_processed_time() is None

        # DownloadProcessor gives up and records the terminal outcome.
        dir_state = DirectoryState(group)
        await dir_state.update_file_state(
            os.path.join(group, "gone.dav"), status="abandoned"
        )

        await poller._advance_completion_watermark()
        assert await poller._get_latest_processed_time() == base + timedelta(hours=2)

    @pytest.mark.asyncio
    async def test_reconcile_ignores_files_behind_the_watermark(
        self, temp_storage, mock_config, mock_camera
    ):
        """Narrowing reconcile's query range is not a filter.

        Cameras return recordings that merely *overlap* the requested window,
        so a game ending just before the watermark still comes back. If the
        pass does not re-check per file it falls through to
        _file_needs_download, which asks whether the .mp4 is on disk — and an
        archived game's deliberately is not. Found by replaying the live
        server's state (watermark 2026-07-12, all July groups archived off
        local disk): reconcile re-queued all five published games.
        """
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )
        await poller._update_latest_processed_time(datetime(2026, 7, 12, 10, 35, 15))

        # Camera still holds an archived game, and returns it despite the
        # narrowed range — exactly what a real Reolink/Dahua search does.
        mock_camera.get_file_list = AsyncMock(
            return_value=[
                {
                    "path": "/archived.dav",
                    "startTime": "2026-07-12 10:30:00",
                    "endTime": "2026-07-12 10:35:15",
                    "size": 5_000_000,
                }
            ]
        )

        await poller._reconcile_files_from_camera()

        poller.download_processor.add_work.assert_not_called()


def _camera_listing(name: str, start: datetime, end: datetime) -> dict:
    """One entry as a camera's get_file_list returns it."""
    return {
        "path": f"/{name}",
        "startTime": start.strftime("%Y-%m-%d %H:%M:%S"),
        "endTime": end.strftime("%Y-%m-%d %H:%M:%S"),
        "size": 5_000_000,
    }


async def _write_contiguous_group(
    storage,
    group_name,
    names,
    base,
    status,
    camera_name: str | None = "default",
    group_status: str | None = None,
):
    """A group of back-to-back 30-minute recordings, all at *status*.

    Path.mkdir, not os.makedirs: conftest patches the latter to a no-op.
    Returns the (name, start, end) triples so a test can list them on the
    camera too. ``camera_name=None`` writes a recording with no camera
    attribution, as files discovered before attribution existed have.
    """
    group_dir = os.path.join(storage, group_name)
    Path(group_dir).mkdir(parents=True, exist_ok=True)
    dir_state = DirectoryState(group_dir)
    triples = []
    for i, name in enumerate(names):
        start = base + timedelta(minutes=30 * i)
        end = start + timedelta(minutes=30)
        path = os.path.join(group_dir, name)
        await dir_state.add_file(
            path,
            RecordingFile(
                start_time=start,
                end_time=end,
                file_path=path,
                status=status,
                metadata=(
                    {"path": f"/{name}", "camera_name": camera_name}
                    if camera_name is not None
                    else {"path": f"/{name}"}
                ),
            ),
        )
        triples.append((name, start, end))
    if group_status is not None:
        await dir_state.update_group_status(group_status)
    return group_dir, triples


class TestPerPollCapCountsOnlyNewWork:
    """``max_files_per_poll`` bounds what a poll *queues*, not what it reads.

    While the watermark is held (a download in flight, a stuck file), every
    poll re-lists the recordings behind the hold. Capping the raw listing
    meant those same already-known files filled the cap on every poll and a
    newer recording was never discovered at all.
    """

    @pytest.mark.asyncio
    async def test_known_files_held_behind_the_watermark_do_not_starve_new_ones(
        self, temp_storage, mock_config, mock_camera
    ):
        mock_config.app.max_files_per_poll = 3
        base = datetime(2026, 7, 1, 10, 0, 0)
        # Five known, unsettled recordings (the watermark is held on them).
        _, known = await _write_contiguous_group(
            temp_storage,
            "2026.07.01-10.00.00",
            [f"known{i}.dav" for i in range(5)],
            base,
            "pending",
        )
        # Two genuinely new recordings, a separate session later that day.
        later = base + timedelta(hours=6)
        new = [
            ("new0.dav", later, later + timedelta(minutes=30)),
            (
                "new1.dav",
                later + timedelta(minutes=30),
                later + timedelta(minutes=60),
            ),
        ]
        mock_camera.get_file_list = AsyncMock(
            return_value=[_camera_listing(n, s, e) for n, s, e in known + new]
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )
        await poller._update_latest_processed_time(base - timedelta(hours=1))

        await poller._sync_files_from_camera()

        queued = sorted(
            os.path.basename(c.args[0].file_path)
            for c in poller.download_processor.add_work.call_args_list
        )
        assert queued == ["new0.dav", "new1.dav"], (
            "the cap was consumed by already-known files and the new "
            f"recordings were never discovered; queued={queued}"
        )

    @pytest.mark.asyncio
    async def test_cap_still_bounds_new_work_oldest_first(
        self, temp_storage, mock_config, mock_camera
    ):
        mock_config.app.max_files_per_poll = 2
        base = datetime(2026, 7, 1, 10, 0, 0)
        listing = [
            _camera_listing(
                f"n{i}.dav",
                base + timedelta(minutes=30 * i),
                base + timedelta(minutes=30 * (i + 1)),
            )
            for i in range(4)
        ]
        # Camera order is not guaranteed; hand them back newest-first.
        mock_camera.get_file_list = AsyncMock(return_value=list(reversed(listing)))
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._sync_files_from_camera()

        queued = [
            os.path.basename(c.args[0].file_path)
            for c in poller.download_processor.add_work.call_args_list
        ]
        assert queued == ["n0.dav", "n1.dav"]

    @pytest.mark.asyncio
    async def test_watermark_never_passes_a_deferred_file(
        self, temp_storage, mock_config, mock_camera, mock_file_system
    ):
        """A deferred file is in no state.json, so the watermark walk cannot
        see it. If the queued file settles within the same poll (a tiny file,
        a fast link) and a newer recording is already known and settled, the
        mark must still stop short of the deferred one -- the poller never
        looks behind its watermark again."""
        # New groups must really be created on disk for their state to persist;
        # conftest's autouse mock makes os.makedirs a no-op.
        mock_file_system["makedirs"].side_effect = lambda p, *a, **kw: Path(p).mkdir(
            parents=True, exist_ok=True
        )
        mock_file_system["exists"].side_effect = os.path.lexists
        mock_config.app.max_files_per_poll = 1
        base = datetime(2026, 7, 1, 10, 0, 0)
        _, newer_known = await _write_contiguous_group(
            temp_storage,
            "2026.07.01-15.00.00",
            ["known_later.dav"],
            base + timedelta(hours=5),
            "complete",
        )
        listing = [
            _camera_listing(
                "queued.dav",
                base + timedelta(hours=1),
                base + timedelta(hours=1, minutes=30),
            ),
            _camera_listing(
                "deferred.dav",
                base + timedelta(hours=2),
                base + timedelta(hours=2, minutes=30),
            ),
        ] + [_camera_listing(n, s, e) for n, s, e in newer_known]
        mock_camera.get_file_list = AsyncMock(return_value=listing)

        dp = _idle_download_processor()

        async def downloads_instantly(rec):
            await DirectoryState(os.path.dirname(rec.file_path)).update_file_state(
                rec.file_path, status="downloaded"
            )

        dp.add_work = AsyncMock(side_effect=downloads_instantly)
        poller = CameraPoller(temp_storage, mock_config, mock_camera, dp)
        await poller._update_latest_processed_time(base)

        await poller._sync_files_from_camera()

        mark = await poller._get_latest_processed_time()
        assert mark < base + timedelta(hours=2, minutes=30), (
            f"watermark {mark} passed the deferred recording, which was never "
            "discovered"
        )
        await poller._sync_files_from_camera()
        queued = [
            os.path.basename(c.args[0].file_path) for c in dp.add_work.call_args_list
        ]
        assert queued == ["queued.dav", "deferred.dav"]


def _two_camera_config(config):
    """The same Config with a second camera sharing the storage path."""
    config.cameras.append(
        CameraConfig(
            name="other",
            type="reolink",
            device_ip="127.0.0.2",
            username="admin",
            password="password",
        )
    )
    return config


class TestWatermarkIsPerCamera:
    """Each camera's watermark is computed from that camera's recordings only.

    Every poller shares one storage path. Walking every group there let
    another camera's settled recordings push this camera's watermark past
    footage it had never even discovered -- and the poller never looks behind
    its watermark again.
    """

    @pytest.mark.asyncio
    async def test_another_cameras_settled_work_does_not_advance_this_mark(
        self, temp_storage, mock_config, mock_camera
    ):
        _two_camera_config(mock_config)
        await _write_contiguous_group(
            temp_storage,
            "2026.07.01-10.00.00",
            ["theirs0.dav", "theirs1.dav"],
            datetime(2026, 7, 1, 10, 0, 0),
            "complete",
            camera_name="other",
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._advance_completion_watermark()

        assert await poller._get_latest_processed_time() is None, (
            "camera 'default' has discovered nothing; another camera's "
            "settled recordings must not move its watermark"
        )

    @pytest.mark.asyncio
    async def test_own_recordings_still_advance_the_mark(
        self, temp_storage, mock_config, mock_camera
    ):
        _two_camera_config(mock_config)
        base = datetime(2026, 7, 1, 10, 0, 0)
        await _write_contiguous_group(
            temp_storage,
            "2026.07.01-10.00.00",
            ["mine0.dav"],
            base,
            "complete",
            camera_name="default",
        )
        # The other camera has an unsettled file earlier: not ours to wait on.
        await _write_contiguous_group(
            temp_storage,
            "2026.07.01-08.00.00",
            ["theirs.dav"],
            base - timedelta(hours=2),
            "pending",
            camera_name="other",
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._advance_completion_watermark()

        assert await poller._get_latest_processed_time() == base + timedelta(minutes=30)

    @pytest.mark.asyncio
    async def test_unattributed_settled_files_cannot_push_a_multi_camera_mark(
        self, temp_storage, mock_config, mock_camera
    ):
        """A recording with no camera_name (written before attribution) could
        be any camera's; with several cameras it must not move this mark."""
        _two_camera_config(mock_config)
        await _write_contiguous_group(
            temp_storage,
            "2026.07.01-10.00.00",
            ["legacy.dav"],
            datetime(2026, 7, 1, 10, 0, 0),
            "complete",
            camera_name=None,
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._advance_completion_watermark()

        assert await poller._get_latest_processed_time() is None

    @pytest.mark.asyncio
    async def test_unattributed_unsettled_files_still_hold_a_multi_camera_mark(
        self, temp_storage, mock_config, mock_camera
    ):
        """...but it may be ours, so an unfinished one still holds the line."""
        _two_camera_config(mock_config)
        base = datetime(2026, 7, 1, 10, 0, 0)
        await _write_contiguous_group(
            temp_storage,
            "2026.07.01-10.00.00",
            ["legacy.dav"],
            base,
            "download_failed",
            camera_name=None,
        )
        await _write_contiguous_group(
            temp_storage,
            "2026.07.01-14.00.00",
            ["mine.dav"],
            base + timedelta(hours=4),
            "complete",
            camera_name="default",
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._advance_completion_watermark()

        assert await poller._get_latest_processed_time() is None


class TestSettledGroupsMatchTheAuditor:
    """A group the StateAuditor treats as past download is settled here too.

    The auditor stops re-queuing files once a group is combined (or later),
    and DownloadProcessor refuses them. A stale non-terminal file entry left
    in such a group -- the camera re-listing an in-progress "_000000_" segment
    under its final name is the known source -- is then never retried and
    never abandoned, so a watermark that still waited on it would wait
    forever, and hold every later game's archive with it.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "group_status",
        ["combined", "trimmed", "ball_tracking_complete", "pipeline_complete"],
    )
    async def test_stale_file_in_a_past_download_group_does_not_hold_the_mark(
        self, temp_storage, mock_config, mock_camera, group_status
    ):
        base = datetime(2026, 7, 1, 10, 0, 0)
        await _write_contiguous_group(
            temp_storage,
            "2026.07.01-10.00.00",
            ["seg0.dav", "zombie_000000.dav"],
            base,
            "pending",
            group_status=group_status,
        )
        await _write_contiguous_group(
            temp_storage,
            "2026.07.02-10.00.00",
            ["next_game.dav"],
            base + timedelta(days=1),
            "complete",
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )

        await poller._advance_completion_watermark()

        assert await poller._get_latest_processed_time() == base + timedelta(
            days=1, minutes=30
        )

    def test_poller_and_auditor_share_one_definition(self):
        from video_grouper.task_processors import state_auditor
        from video_grouper.task_processors.camera_poller import (
            SETTLED_GROUP_STATUSES,
        )

        assert state_auditor._DOWNLOAD_DONE_STATUSES == SETTLED_GROUP_STATUSES


# ---------------------------------------------------------------------------
# Multi-computer: the device link decides which cameras this install polls
# (against the interface -- FakeDeviceLink behind a DeviceLinkProcessor)
# ---------------------------------------------------------------------------


async def _wired_poller(temp_storage, mock_config, mock_camera, camera_enabled):
    from video_grouper.integrations.device_link.fake import FakeDeviceLink
    from video_grouper.task_processors.device_link_processor import (
        DeviceLinkProcessor,
    )

    link = FakeDeviceLink.replying(camera_enabled=camera_enabled)
    device = DeviceLinkProcessor(temp_storage, mock_config, link)
    await device.discover_work()  # one heartbeat
    poller = _make_poller(temp_storage, mock_config, mock_camera)
    poller.is_camera_enabled = device.is_camera_enabled
    return poller


@pytest.mark.asyncio
async def test_camera_disabled_on_this_machine_is_not_polled(
    temp_storage, mock_config, mock_camera
):
    poller = await _wired_poller(
        temp_storage, mock_config, mock_camera, {"default": False}
    )
    await poller.discover_work()
    mock_camera.check_availability.assert_not_called()
    # Another computer polls it: this install claims nothing about reaching it.
    mock_camera.forget_poll.assert_called_once_with()
    mock_camera.record_poll.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [True, False])
async def test_each_poll_records_whether_the_camera_was_reached(
    temp_storage, mock_config, mock_camera, available
):
    """The poll's own availability check is the contact report: no extra
    camera call."""
    mock_camera.check_availability.return_value = available
    poller = _make_poller(temp_storage, mock_config, mock_camera)
    await poller.discover_work()
    mock_camera.check_availability.assert_called_once()
    mock_camera.record_poll.assert_called_once_with(available)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "camera_enabled", [None, {}, {"default": True}, {"other-camera": False}]
)
async def test_camera_enabled_or_unknown_is_polled(
    temp_storage, mock_config, mock_camera, camera_enabled
):
    mock_camera.check_availability.return_value = False
    poller = await _wired_poller(temp_storage, mock_config, mock_camera, camera_enabled)
    await poller.discover_work()
    mock_camera.check_availability.assert_called_once()


class TestSkippedDownloadsAreSettled:
    """A file a person skipped is settled: the watermark passes it and the
    poller never queues it again. Without this a corrupt recording the camera
    keeps listing pins the watermark -- and every later game's archive --
    until someone edits state.json by hand."""

    @pytest.mark.asyncio
    async def test_watermark_passes_a_skipped_file(
        self, temp_storage, mock_config, mock_camera
    ):
        from video_grouper.models.directory_state import skip_download

        base = datetime(2026, 7, 1, 10, 0, 0)
        group_dir, triples = await _write_contiguous_group(
            temp_storage,
            "2026.07.01-10.00.00",
            ["a.dav", "b.dav", "c.dav"],
            base,
            "downloaded",
        )
        await DirectoryState(group_dir).update_file_state(
            os.path.join(group_dir, "b.dav"), status="download_failed"
        )
        poller = CameraPoller(
            temp_storage, mock_config, mock_camera, _idle_download_processor()
        )
        await poller._advance_completion_watermark()
        assert await poller._get_latest_processed_time() == triples[0][2], (
            "precondition: the failing b.dav holds the watermark"
        )

        skip_download(temp_storage, "2026.07.01-10.00.00", "b.dav", by="dashboard")
        await poller._advance_completion_watermark()

        assert await poller._get_latest_processed_time() == triples[2][2]

    @pytest.mark.asyncio
    async def test_reconcile_does_not_requeue_a_skipped_file(
        self, temp_storage, mock_config, mock_camera, mock_file_system
    ):
        """Reconcile asks the disk, and a skipped file is not on it. Ahead of
        the watermark (an earlier file still holds it) that must not read as
        'needs download'."""
        from video_grouper.models.directory_state import skip_download

        base = (datetime.now() - timedelta(days=3)).replace(microsecond=0)
        await _write_contiguous_group(
            temp_storage,
            base.strftime("%Y.%m.%d-%H.%M.%S"),
            ["held.dav"],
            base,
            "download_failed",
        )
        later = base + timedelta(days=1)
        later_name = later.strftime("%Y.%m.%d-%H.%M.%S")
        _, triples = await _write_contiguous_group(
            temp_storage, later_name, ["corrupt.dav"], later, "download_failed"
        )
        skip_download(temp_storage, later_name, "corrupt.dav", by="dashboard")

        # Neither recording is on local disk.
        mock_file_system["exists"].side_effect = lambda p: not str(p).endswith(".dav")
        fmt = "%Y-%m-%d %H:%M:%S"
        mock_camera.get_file_list = AsyncMock(
            return_value=[
                {
                    "path": "/held.dav",
                    "startTime": base.strftime(fmt),
                    "endTime": (base + timedelta(minutes=30)).strftime(fmt),
                },
                {
                    "path": "/corrupt.dav",
                    "startTime": triples[0][1].strftime(fmt),
                    "endTime": triples[0][2].strftime(fmt),
                },
            ]
        )
        dp = _idle_download_processor()
        poller = CameraPoller(temp_storage, mock_config, mock_camera, dp)

        await poller._reconcile_files_from_camera()

        queued = [c.args[0].file_path for c in dp.add_work.call_args_list]
        assert [os.path.basename(p) for p in queued] == ["held.dav"], (
            "the unskipped file is retried; the skipped one never is"
        )


class TestRecheckLeavesHomeRecordings:
    """The hourly check for missing files fetches games, not what the camera
    recorded while it was connected here."""

    # Connected 10:00 to 11:00 UTC, which is 05:00 to 06:00 on the camera's clock.
    CONNECTED = (
        datetime(2023, 1, 1, 10, 0, tzinfo=pytz.utc),
        datetime(2023, 1, 1, 11, 0, tzinfo=pytz.utc),
    )

    async def _fetched(self, storage, config, camera, *spans, frames=None, known=()):
        """The names the check queues for recordings made at *spans*."""
        camera.get_connected_timeframes.return_value = (
            [self.CONNECTED] if frames is None else frames
        )
        camera.get_file_list.return_value = [
            {"path": f"/{name}.mp4", "startTime": start, "endTime": end, "size": 9}
            for name, start, end in spans
        ]
        for name, start, end in spans:
            if name in known:
                group = find_group_directory(datetime.fromisoformat(start), storage, [])
                path = os.path.join(group, f"{name}.mp4")
                await DirectoryState(group).add_file(
                    path,
                    RecordingFile(
                        start_time=datetime.fromisoformat(start),
                        end_time=datetime.fromisoformat(end),
                        file_path=path,
                        metadata={},
                    ),
                )
        poller = _make_poller(storage, config, camera)
        poller.download_processor.add_work = AsyncMock()
        await poller._reconcile_files_from_camera()
        return [
            os.path.basename(call.args[0].file_path)
            for call in poller.download_processor.add_work.await_args_list
        ]

    @pytest.mark.asyncio
    async def test_made_while_connected_stays_on_the_camera(
        self, temp_storage, mock_config, mock_camera
    ):
        fetched = await self._fetched(
            temp_storage,
            mock_config,
            mock_camera,
            ("home", "2023-01-01 05:10:00", "2023-01-01 05:15:00"),
            ("field", "2023-01-01 07:00:00", "2023-01-01 07:05:00"),
        )
        assert fetched == ["field.mp4"]
        # and it leaves no empty folder behind for the home recording
        assert [d for d in os.listdir(temp_storage) if d.startswith("2023")] == [
            "2023.01.01-07.00.00"
        ]

    @pytest.mark.asyncio
    async def test_made_during_the_connection_that_is_still_open(
        self, temp_storage, mock_config, mock_camera
    ):
        now = datetime.now(pytz.timezone("America/New_York")).replace(microsecond=0)
        start = (now - timedelta(minutes=20)).strftime("%Y-%m-%d %H:%M:%S")
        end = (now - timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S")
        fetched = await self._fetched(
            temp_storage,
            mock_config,
            mock_camera,
            ("home", start, end),
            frames=[(datetime.now(pytz.utc) - timedelta(hours=1), None)],
        )
        assert fetched == []

    @pytest.mark.asyncio
    async def test_began_or_ended_away_is_still_fetched(
        self, temp_storage, mock_config, mock_camera
    ):
        fetched = await self._fetched(
            temp_storage,
            mock_config,
            mock_camera,
            ("arriving", "2023-01-01 04:58:00", "2023-01-01 05:03:00"),
            ("leaving", "2023-01-01 05:58:00", "2023-01-01 06:03:00"),
        )
        assert fetched == ["arriving.mp4", "leaving.mp4"]

    @pytest.mark.asyncio
    async def test_already_in_a_group_is_still_fetched(
        self, temp_storage, mock_config, mock_camera
    ):
        fetched = await self._fetched(
            temp_storage,
            mock_config,
            mock_camera,
            ("picked", "2023-01-01 05:10:00", "2023-01-01 05:15:00"),
            known=("picked",),
        )
        assert fetched == ["picked.mp4"]
