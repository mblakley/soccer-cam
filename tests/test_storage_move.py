"""What comes along when the video folder changes."""

import json
from datetime import datetime, timedelta

import pytest

from video_grouper.utils import older_recordings, service_state, storage_move
from video_grouper.utils.config import CameraConfig, Config, StorageConfig


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system."""
    yield None


@pytest.fixture
def notes(monkeypatch):
    values: dict[str, str] = {}
    monkeypatch.setattr(service_state, "read", values.get)
    monkeypatch.setattr(service_state, "write", values.__setitem__)
    return values


@pytest.fixture
def folders(tmp_path, notes):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    notes[service_state.STORAGE_IN_USE] = str(old)
    return old, new


@pytest.fixture
def config(tmp_path):
    camera = CameraConfig(
        name="field", type="reolink", device_ip="192.0.2.1", username="u", password="p"
    )
    return Config(storage=StorageConfig(path=str(tmp_path / "new")), cameras=[camera])


def _state(folder, **cameras):
    entries = {name: {"latest_video_time": time} for name, time in cameras.items()}
    (folder / "camera_state.json").write_text(json.dumps(entries), encoding="utf-8")


def _reached(folder):
    state = json.loads((folder / "camera_state.json").read_text(encoding="utf-8"))
    return {name: entry.get("latest_video_time") for name, entry in state.items()}


def test_what_was_downloaded_is_not_downloaded_again(folders, config, notes):
    old, new = folders
    _state(old, field="2026-12-01 10:00:00")
    (old / "2026.12.01-10.00.00").mkdir()
    storage_move.follow(new, config)
    assert _reached(new) == {"field": "2026-12-01 10:00:00"}
    assert notes[service_state.STORAGE_IN_USE] == str(new)
    assert (old / "2026.12.01-10.00.00").is_dir()  # videos stay
    assert not (new / "2026.12.01-10.00.00").exists()


def test_back_in_an_earlier_folder_the_later_state_counts(folders, config):
    old, new = folders
    _state(old, field="2026-12-01 10:00:00", other="2026-01-01 10:00:00")
    _state(new, field="2026-11-01 10:00:00", other="2026-02-02 10:00:00")
    storage_move.follow(new, config)
    assert _reached(new) == {
        "field": "2026-12-01 10:00:00",
        "other": "2026-02-02 10:00:00",
    }


def test_connections_move_and_one_already_there_is_kept(folders, config):
    old, new = folders
    for name in ("youtube", "google_drive"):
        (old / name).mkdir()
        (old / name / "token.json").write_text("old", encoding="utf-8")
    (new / "youtube").mkdir()
    (new / "youtube" / "token.json").write_text("new", encoding="utf-8")
    (old / "ntfy_processed.jsonl").write_text("{}", encoding="utf-8")
    storage_move.follow(new, config)
    assert (new / "youtube" / "token.json").read_text(encoding="utf-8") == "new"
    assert (new / "google_drive" / "token.json").read_text(encoding="utf-8") == "old"
    assert not (old / "google_drive" / "token.json").exists()
    assert (new / "ntfy_processed.jsonl").exists()


def test_when_the_old_drive_is_gone_it_goes_on_where_it_was(folders, config, notes):
    """No game is uploaded twice by itself; earlier ones are offered."""
    old, new = folders
    _state(old, field="2026-12-01 10:00:00")
    storage_move.follow(old, config)
    (old / "camera_state.json").unlink()
    old.rmdir()
    storage_move.follow(new, config)
    assert _reached(new) == {"field": "2026-12-01 10:00:00"}
    first = older_recordings.first_recording_time(str(new), "field")
    assert first == datetime(2026, 12, 1, 10)
    assert not older_recordings.needs_camera_clock(str(new), "field")
    assert notes[service_state.STORAGE_IN_USE] == str(new)


def test_when_nothing_is_known_only_new_recordings_are_taken(folders, config, notes):
    old, new = folders
    old.rmdir()
    storage_move.follow(new, config)
    first = older_recordings.first_recording_time(str(new), "field")
    # In [APP] timezone or this computer's, whichever is earlier.
    assert first is not None and datetime.now() - first < timedelta(days=1)
    assert _reached(new) == {"field": None}


def test_the_same_folder_or_a_first_start_changes_nothing(folders, config, notes):
    old, new = folders
    storage_move.follow(old, config)
    assert list(old.iterdir()) == []
    notes.clear()
    storage_move.follow(new, config)
    assert list(new.iterdir()) == []
    assert notes == {service_state.STORAGE_IN_USE: str(new)}  # no camera yet


def test_a_problem_does_not_stop_the_service(folders, config, monkeypatch):
    def broken(*args):
        raise RuntimeError("no")

    monkeypatch.setattr(storage_move, "_carry_over", broken)
    storage_move.follow(folders[1], config)
