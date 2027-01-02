"""Cookie-keyed in-memory wizard state.

One concurrent wizard at a time is fine; the state lives only for the
duration of a sign-up. Aborting (closing the tab) discards it. State
is intentionally NOT persisted across service restarts — the wizard
is short-lived.
"""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_STATE_COOKIE = "soccer_cam_wizard"


@dataclass
class WizardState:
    storage_path: str = ""
    # The folder the settings named when the storage step was last answered. One
    # chosen in the tray's "Change video folder..." since then goes before the answer.
    storage_in_settings: str = ""
    # Whether YouTube was connected when someone opened setup again. Then its
    # uploads stay on or off, as chosen in Settings.
    youtube_was_connected: bool = False
    ttt_team_id: str = ""
    ttt_team_name: str = ""
    camera_type: str = "dahua"  # 'dahua' | 'reolink'
    camera_name: str = "default"
    camera_ip: str = ""
    camera_username: str = "admin"
    camera_password: str = ""
    # The password above was filled in from Team Tech Tools.
    password_from_ttt: bool = False
    # The password above was typed in this setup.
    password_typed: bool = False
    # Set when the camera accepted a typed password: its serial number, under
    # which Team Tech Tools is given the password when setup is saved.
    share_serial: str = ""
    # Connecting the camera is part of normal onboarding, but the step can be
    # skipped (no camera to hand yet). A skipped step writes no camera; one is
    # added later from the dashboard, which re-enters the wizard here.
    camera_skipped: bool = False
    # The camera's identity, read at the camera-settings step, so setup can
    # recognise a camera it already has (a rescan after an address change
    # updates that camera instead of adding another).
    camera_serial: str = ""
    camera_mac: str = ""
    # The ball-tracking answer (see pipeline/tracking_choice.py). Empty: the step
    # was not reached, so a first setup gets homegrown and a finished one keeps
    # what it has.
    tracking: str = ""
    autocam_path: str = ""
    # The camera-settings step's outcome, one {"group", "status", "summary"}
    # per group, for the summary page. Empty: not run (or not a Reolink).
    camera_settings: list[dict] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return bool(self.storage_path and (self.camera_ip or self.camera_skipped))


_states: dict[str, WizardState] = {}


def get_or_create(token: str | None) -> tuple[str, WizardState]:
    """Return ``(token, state)``. Mints a new token when none is supplied."""
    if token and token in _states:
        return token, _states[token]
    new_token = secrets.token_urlsafe(24)
    _states[new_token] = WizardState()
    return new_token, _states[new_token]


def get(token: str | None) -> WizardState | None:
    if not token:
        return None
    return _states.get(token)


def discard(token: str | None) -> None:
    if token and token in _states:
        del _states[token]


def cookie_name() -> str:
    return _STATE_COOKIE
