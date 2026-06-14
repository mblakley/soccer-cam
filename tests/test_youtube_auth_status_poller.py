"""Tests for the tray-side YouTubeAuthStatusPoller transition rules.

The poller watches the ``youtube_auth_needed`` flag the service writes and
bridges it to the tray:

  - flag appearing fires on_needed once with the error message
  - a repeated flag does not refire
  - the flag clearing fires on_cleared once
  - flags for other providers are ignored
"""

from __future__ import annotations

from unittest.mock import MagicMock

from video_grouper.tray.main import YouTubeAuthStatusPoller


def _make():
    on_needed = MagicMock()
    on_cleared = MagicMock()
    return (
        YouTubeAuthStatusPoller("storage", on_needed, on_cleared),
        on_needed,
        on_cleared,
    )


def test_flag_appearing_fires_on_needed_with_message():
    poller, on_needed, on_cleared = _make()
    poller._handle_flags([{"provider": "youtube", "last_error": "invalid_grant"}])
    on_needed.assert_called_once_with("invalid_grant")
    on_cleared.assert_not_called()


def test_repeated_flag_does_not_refire():
    poller, on_needed, _ = _make()
    flags = [{"provider": "youtube", "last_error": "x"}]
    poller._handle_flags(flags)
    poller._handle_flags(flags)
    on_needed.assert_called_once()


def test_flag_clearing_fires_on_cleared():
    poller, on_needed, on_cleared = _make()
    poller._handle_flags([{"provider": "youtube", "last_error": "x"}])
    poller._handle_flags([])
    on_cleared.assert_called_once()


def test_other_provider_ignored():
    poller, on_needed, on_cleared = _make()
    poller._handle_flags([{"provider": "teamsnap", "last_error": "x"}])
    on_needed.assert_not_called()
    on_cleared.assert_not_called()


def test_missing_message_uses_default():
    poller, on_needed, _ = _make()
    poller._handle_flags([{"provider": "youtube"}])
    on_needed.assert_called_once()
    assert "re-auth" in on_needed.call_args.args[0].lower()
