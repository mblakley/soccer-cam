"""Tests for the note the installer leaves about how far it got."""

import pytest

from video_grouper.update.nsis_marker import read_and_clear_marker
from video_grouper.utils import service_state


@pytest.fixture
def notes(monkeypatch):
    """The registry key, without touching the real one."""
    values: dict[str, str] = {}
    monkeypatch.setattr(service_state, "read", values.get)
    monkeypatch.setattr(service_state, "clear", lambda name: values.pop(name, None))
    return values


def test_nothing_noted_returns_none(notes):
    assert read_and_clear_marker() is None


@pytest.mark.parametrize("phase", ["complete", "scheduled-task-registered"])
def test_a_phase_is_read_once(notes, phase):
    """A non-complete value signals a failed install. The reader
    doesn't interpret -- the processor decides what to journal."""
    notes[service_state.INSTALL_PHASE] = phase
    assert read_and_clear_marker() == phase
    # And the note is gone -- next service start won't double-log.
    assert notes == {}


def test_an_empty_note_returns_none(notes):
    notes[service_state.INSTALL_PHASE] = " "
    assert read_and_clear_marker() is None
