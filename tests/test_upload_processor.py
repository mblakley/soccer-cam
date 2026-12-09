"""Tests for the UploadProcessor."""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from video_grouper.integrations.recordings.fake import FakeRecordingSink
from video_grouper.models import DirectoryState
from video_grouper.pipeline.stabilization_publication import (
    prepare_publication,
    read_publication,
    render_identity,
)
from video_grouper.task_processors.tasks.upload import YoutubeUploadTask
from video_grouper.task_processors.upload_processor import UploadProcessor


@pytest.fixture
def temp_storage():
    """Create a temporary storage directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def mock_config():
    """Create a mock configuration object."""
    config = Mock()
    config.youtube = Mock()
    config.youtube.enabled = True
    config.youtube.privacy_status = "unlisted"
    config.youtube.use_mock = False
    config.ntfy = Mock()
    config.ntfy.enabled = False
    return config


def create_mock_youtube_upload_task(group_dir: str) -> YoutubeUploadTask:
    """Create a mock YoutubeUploadTask with required dependencies."""
    return YoutubeUploadTask(group_dir=group_dir)


def _abs_group(storage: str) -> str:
    """An absolute group folder on every OS ("/test/group" isn't on Windows)."""
    return os.path.join(storage, "group")


@pytest.mark.asyncio
@pytest.mark.parametrize("playable", [True, False])
async def test_stabilization_upload_publishes_only_the_new_playable_render(
    tmp_path, mock_config, playable
):
    group = tmp_path / "2026.12.08-10.00.00"
    media = group / "videos"
    media.mkdir(parents=True)
    (media / "match-raw.mp4").write_bytes(b"full-field")
    candidate = media / "match.mp4"
    candidate.write_bytes(b"new stabilized output")
    before = {
        "status": "pipeline_complete",
        "uploaded_videos": {"raw": "raw-1", "processed": "old-1"},
    }
    prepare_publication(before, "request-1", render_identity(candidate), upload=True)
    (group / "state.json").write_text(json.dumps(before), encoding="utf-8")
    (group / "reprocess_request.json").write_text(
        json.dumps({"request_id": "request-1", "stabilization_strength": "heavy"}),
        encoding="utf-8",
    )
    processor = UploadProcessor(str(tmp_path), mock_config)
    sink = FakeRecordingSink()
    processor.recordings = sink
    item = YoutubeUploadTask(group_dir=group.name)

    async def provider(upload):
        state = DirectoryState(str(group))
        # Saved as the real upload saves it: bound to the attempt it was for.
        upload._receipt_saver(state, "processed", None, upload.publication)(
            "candidate-1"
        )
        upload.youtube_video_id = "candidate-1"
        upload.raw_youtube_video_id = "raw-1"
        upload.youtube_outcome = "ready" if playable else "blocked"
        upload.youtube_reason = "Rejected by test provider" if not playable else ""
        upload.youtube_ready_ids = {"raw": "raw-1"}
        if playable:
            state.mark_youtube_playable(["candidate-1", "raw-1"])
        return playable

    with (
        patch.object(processor, "_upload_to_youtube", side_effect=provider),
        patch(
            "video_grouper.task_processors.upload_processor._first_recording_start",
            return_value=datetime(2026, 12, 8),
        ),
    ):
        await processor.process_item(item)
    publication = read_publication(group)
    assert publication is not None
    assert publication["previous_video_id"] == "old-1"
    if playable:
        assert (
            publication["status"] == "published"
            and publication["video_id"] == "candidate-1"
            and publication["uploaded_id"] == "candidate-1"
        )
        assert sink.published_videos[0][1] == "https://youtu.be/candidate-1"
        assert DirectoryState(str(group)).status == "complete"
    else:
        assert publication["status"] == "blocked"
        assert sink.published_videos == []
        assert DirectoryState(str(group)).get_uploaded_videos()["processed"] == "old-1"
        assert DirectoryState(str(group)).status == "upload_blocked"


class TestUploadProcessor:
    """Test the UploadProcessor."""

    @pytest.mark.asyncio
    async def test_upload_processor_initialization(self, temp_storage, mock_config):
        """Test UploadProcessor initialization."""
        processor = UploadProcessor(temp_storage, mock_config)

        assert processor.storage_path == temp_storage
        assert processor.config == mock_config
        assert processor.ntfy_service is None

    @pytest.mark.asyncio
    async def test_upload_processor_initialization_with_ntfy_service(
        self, temp_storage, mock_config
    ):
        """Test UploadProcessor initialization with ntfy_service."""
        mock_ntfy = Mock()
        processor = UploadProcessor(temp_storage, mock_config, ntfy_service=mock_ntfy)

        assert processor.ntfy_service is mock_ntfy

    @pytest.mark.asyncio
    async def test_upload_task_auth_failure_no_token(self, temp_storage, mock_config):
        """Test upload task when token file doesn't exist (auth check fails)."""
        group_dir = os.path.join(temp_storage, "2023.01.01-10.00.00")

        processor = UploadProcessor(temp_storage, mock_config)

        upload_task = create_mock_youtube_upload_task(group_dir)
        # ensure_valid_token will fail because no credentials/token files exist
        # process_item catches the RuntimeError internally
        await processor.process_item(upload_task)

        # Should complete without raising (error is caught and logged)

    @pytest.mark.asyncio
    async def test_upload_task_processing_success(self, temp_storage, mock_config):
        """Test successful upload task processing."""
        group_dir = "/test/group"

        processor = UploadProcessor(temp_storage, mock_config)

        with (
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(True, "Token is valid"),
            ),
            patch.object(
                YoutubeUploadTask, "execute", new_callable=AsyncMock
            ) as mock_execute,
        ):
            mock_execute.return_value = True

            upload_task = create_mock_youtube_upload_task(group_dir)
            await processor.process_item(upload_task)

            mock_execute.assert_called_once_with(
                youtube_config=mock_config.youtube,
                ntfy_service=None,
                storage_path=temp_storage,
                teams=mock_config.teams,
                finalize_group=False,
            )

    @pytest.mark.asyncio
    async def test_upload_task_processing_failure(self, temp_storage, mock_config):
        """Test failed upload task processing."""
        group_dir = "/test/group"

        processor = UploadProcessor(temp_storage, mock_config)

        with (
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(True, "Token is valid"),
            ),
            patch.object(
                YoutubeUploadTask, "execute", new_callable=AsyncMock
            ) as mock_execute,
        ):
            mock_execute.return_value = False

            upload_task = create_mock_youtube_upload_task(group_dir)
            await processor.process_item(upload_task)

            mock_execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_upload_task_processing_exception(self, temp_storage, mock_config):
        """Test upload task processing with exception."""
        group_dir = "/test/group"

        processor = UploadProcessor(temp_storage, mock_config)

        with (
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(True, "Token is valid"),
            ),
            patch.object(
                YoutubeUploadTask, "execute", new_callable=AsyncMock
            ) as mock_execute,
        ):
            mock_execute.side_effect = Exception("Upload error")

            upload_task = create_mock_youtube_upload_task(group_dir)
            await processor.process_item(upload_task)

            # Should complete without raising the exception

    @pytest.mark.asyncio
    async def test_upload_task_no_playlist_config(self, temp_storage):
        """Test upload task when no playlist configuration is available."""
        config = Mock()
        config.youtube = Mock()
        config.youtube.enabled = True
        config.youtube.use_mock = False
        config.ntfy = Mock()
        config.ntfy.enabled = False

        group_dir = "/test/group"

        processor = UploadProcessor(temp_storage, config)

        with (
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(True, "Token is valid"),
            ),
            patch.object(
                YoutubeUploadTask, "execute", new_callable=AsyncMock
            ) as mock_execute,
        ):
            mock_execute.return_value = True

            upload_task = create_mock_youtube_upload_task(group_dir)
            await processor.process_item(upload_task)

            mock_execute.assert_called_once()

    def test_get_item_key(self, temp_storage, mock_config):
        """Test getting unique key for BaseUploadTask."""
        processor = UploadProcessor(temp_storage, mock_config)

        # Test YouTube upload task
        youtube_task = create_mock_youtube_upload_task("/test/path/group")
        key = processor.get_item_key(youtube_task)
        assert key == "youtube_upload:/test/path/group"

    def test_get_state_file_name(self, temp_storage, mock_config):
        """Test getting state file name."""
        processor = UploadProcessor(temp_storage, mock_config)

        state_file_name = processor.get_state_file_name()

        assert state_file_name == "upload_queue_state.json"


class TestUploadProcessorAuthCheck:
    """Tests for YouTube token validation in UploadProcessor."""

    @pytest.mark.asyncio
    async def test_auth_failure_sends_ntfy_notification(
        self, temp_storage, mock_config
    ):
        """When token validation fails and ntfy_service is set, send notification."""
        mock_ntfy = Mock()
        mock_ntfy.send_notification = AsyncMock(return_value=True)

        processor = UploadProcessor(temp_storage, mock_config, ntfy_service=mock_ntfy)

        with patch(
            "video_grouper.utils.youtube_upload.ensure_valid_token",
            return_value=(False, "Token expired. Please re-authenticate via tray."),
        ):
            upload_task = create_mock_youtube_upload_task("/test/group")
            await processor.process_item(upload_task)

            # NTFY notification should have been sent
            mock_ntfy.send_notification.assert_called_once_with(
                title="YouTube Authentication Required",
                message="Token expired. Please re-authenticate via tray.",
            )

    @pytest.mark.asyncio
    async def test_auth_failure_no_ntfy_service(self, temp_storage, mock_config):
        """When token validation fails and no ntfy_service, just log error."""
        processor = UploadProcessor(temp_storage, mock_config)
        assert processor.ntfy_service is None

        with patch(
            "video_grouper.utils.youtube_upload.ensure_valid_token",
            return_value=(False, "No token found."),
        ):
            upload_task = create_mock_youtube_upload_task("/test/group")
            # Should not raise even without ntfy_service
            await processor.process_item(upload_task)

    @pytest.mark.asyncio
    async def test_auth_failure_ntfy_send_fails(self, temp_storage, mock_config):
        """When NTFY notification itself fails, process_item still handles it."""
        mock_ntfy = Mock()
        mock_ntfy.send_notification = AsyncMock(
            side_effect=Exception("NTFY send failed")
        )

        processor = UploadProcessor(temp_storage, mock_config, ntfy_service=mock_ntfy)

        with patch(
            "video_grouper.utils.youtube_upload.ensure_valid_token",
            return_value=(False, "Token expired."),
        ):
            upload_task = create_mock_youtube_upload_task("/test/group")
            # Should not raise even when NTFY fails
            await processor.process_item(upload_task)

    @pytest.mark.asyncio
    async def test_auth_success_proceeds_to_execute(self, temp_storage, mock_config):
        """When token is valid, task execute is called with correct args."""
        mock_ntfy = Mock()
        processor = UploadProcessor(temp_storage, mock_config, ntfy_service=mock_ntfy)

        with (
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(True, "Token is valid"),
            ),
            patch.object(
                YoutubeUploadTask, "execute", new_callable=AsyncMock
            ) as mock_execute,
        ):
            mock_execute.return_value = True

            upload_task = create_mock_youtube_upload_task("/test/group")
            await processor.process_item(upload_task)

            mock_execute.assert_called_once_with(
                youtube_config=mock_config.youtube,
                ntfy_service=mock_ntfy,
                storage_path=temp_storage,
                teams=mock_config.teams,
                finalize_group=False,
            )

    @pytest.mark.asyncio
    async def test_auth_failure_skips_execute(self, temp_storage, mock_config):
        """When token validation fails, execute is NOT called."""
        processor = UploadProcessor(temp_storage, mock_config)

        with (
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(False, "Token expired."),
            ),
            patch.object(
                YoutubeUploadTask, "execute", new_callable=AsyncMock
            ) as mock_execute,
        ):
            upload_task = create_mock_youtube_upload_task("/test/group")
            await processor.process_item(upload_task)

            mock_execute.assert_not_called()


class TestArchiveHandoff:
    """A finished upload hands its group to the archive queue."""

    @pytest.mark.asyncio
    async def test_archive_task_gets_the_group_resolved_against_storage(
        self, temp_storage, mock_config
    ):
        """Regression: upload tasks carry a group_dir RELATIVE to the storage
        path, and the archive task was handed it verbatim -- so it resolved
        against whatever the process's working directory happened to be."""
        archive_processor = Mock()
        archive_processor.add_work = AsyncMock()
        processor = UploadProcessor(
            temp_storage, mock_config, archive_processor=archive_processor
        )

        with (
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(True, "Token is valid"),
            ),
            patch.object(
                YoutubeUploadTask, "execute", new_callable=AsyncMock
            ) as mock_execute,
        ):
            mock_execute.return_value = True
            await processor.process_item(
                YoutubeUploadTask(group_dir="2026.07.12-10.00.00")
            )

        archive_processor.add_work.assert_awaited_once()
        handed = archive_processor.add_work.await_args.args[0]
        assert os.path.isabs(handed.group_dir)
        assert os.path.normpath(handed.group_dir) == os.path.normpath(
            os.path.join(temp_storage, "2026.07.12-10.00.00")
        )


class TestUploadReportsThroughTheRecordingSink:
    """The processor reports through IRecordingSink only (fake here); the TTT
    implementation is tested in tests/integrations/recordings/."""

    async def _run(
        self,
        temp_storage,
        mock_config,
        succeeded,
        video_id=None,
        raw_video_id=None,
        group=None,
    ):
        from video_grouper.integrations.recordings.fake import FakeRecordingSink

        processor = UploadProcessor(temp_storage, mock_config)
        processor.recordings = FakeRecordingSink()
        group_path = Path(temp_storage) / (group or "group")
        group_path.mkdir()
        task = create_mock_youtube_upload_task(group or _abs_group(temp_storage))

        async def execute(*args, **kwargs):
            # What a real upload sets on the task during the pass.
            task.youtube_video_id = video_id
            task.raw_youtube_video_id = raw_video_id
            return succeeded

        with (
            patch(
                "video_grouper.utils.youtube_upload.ensure_valid_token",
                return_value=(True, "ok"),
            ),
            patch.object(YoutubeUploadTask, "execute", new_callable=AsyncMock) as run,
            patch(
                "video_grouper.task_processors.upload_processor._first_recording_start",
                return_value=__import__("datetime").datetime(2026, 6, 1, 10, 0),
            ),
        ):
            run.side_effect = execute
            await processor.process_item(task)
        return processor.recordings

    @pytest.mark.asyncio
    async def test_success_reports_progress_and_the_published_video(
        self, temp_storage, mock_config
    ):
        sink = await self._run(temp_storage, mock_config, True, video_id="abc")
        assert sink.step_statuses(_abs_group(temp_storage)) == [
            ("upload", "running"),
            ("upload", "complete"),
        ]
        assert sink.steps[-1][1].artifacts == {
            "youtube_url": "https://youtu.be/abc",
            "youtube_video_id": "abc",
        }
        ((group, url, _),) = sink.published_videos
        assert (group, url) == (_abs_group(temp_storage), "https://youtu.be/abc")
        assert sink.full_field_videos == [None]

    @pytest.mark.asyncio
    async def test_success_reports_both_videos_of_the_recording(
        self, temp_storage, mock_config
    ):
        sink = await self._run(
            temp_storage, mock_config, True, video_id="abc", raw_video_id="raw1"
        )
        ((group, url, _),) = sink.published_videos
        assert (group, url) == (_abs_group(temp_storage), "https://youtu.be/abc")
        assert sink.full_field_videos == ["https://youtu.be/raw1"]

    @pytest.mark.asyncio
    async def test_a_recording_without_a_processed_video_reports_the_full_field_one(
        self, temp_storage, mock_config
    ):
        sink = await self._run(temp_storage, mock_config, True, raw_video_id="raw1")
        ((group, url, _),) = sink.published_videos
        assert (group, url) == (_abs_group(temp_storage), None)
        assert sink.full_field_videos == ["https://youtu.be/raw1"]
        # The upload step still carries a link: the full-field video's.
        assert sink.steps[-1][1].artifacts == {
            "youtube_url": "https://youtu.be/raw1",
            "youtube_video_id": "raw1",
        }

    @pytest.mark.asyncio
    async def test_a_relative_group_is_reported_under_the_storage_path(
        self, temp_storage, mock_config
    ):
        """Upload tasks carry group_dir relative to storage. The reports must
        name the group's real folder, not one under the working directory
        (only the Windows service runs from the storage folder)."""
        sink = await self._run(
            temp_storage,
            mock_config,
            True,
            video_id="abc",
            group="2026.06.01-10.00.00",
        )
        expected = os.path.join(temp_storage, "2026.06.01-10.00.00")
        ((group, _, _),) = sink.published_videos
        assert os.path.normpath(group) == os.path.normpath(expected)
        assert {os.path.normpath(g) for g, _ in sink.steps} == {
            os.path.normpath(expected)
        }

    @pytest.mark.asyncio
    async def test_failure_reports_failed_and_publishes_nothing(
        self, temp_storage, mock_config
    ):
        sink = await self._run(temp_storage, mock_config, False)
        assert sink.step_statuses() == [("upload", "running"), ("upload", "failed")]
        assert sink.published_videos == []
