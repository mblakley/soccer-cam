"""How far the last run of the Windows installer got.

NSIS doesn't natively log to a file. Instead ``installer.nsi`` notes each phase it
reaches where the service can read and remove it (``utils/service_state.py``),
overwriting the previous one. If the installer crashes or aborts, the note stays at
the last phase it reached, and the service can tell how far the upgrade got.

Phases (defined in ``installer.nsi``):

  started -> updater-registered -> files-copied -> service-installed ->
  scheduled-task-registered -> service-started ->
  tray-launched -> complete

Plus the terminal failure phases, each written immediately before the installer
aborts:

  service-stop-timeout     the service never reached STOPPED
  process-kill-timeout     the tray survived taskkill /F
  files-copy-failed        File /r could not write some of the payload
  updater-register-failed  the updater service could not be set up
  data-access-failed       a new install could not open its data folder to
                           the service's account
  service-account-failed   Windows refused to give the service its account

If it reads ``complete``, the install ran to the end. Anything else is the
failure-furthest point reached. None means no install has run since the service
last looked (it removes the note after journaling it).
"""

from video_grouper.utils import service_state


def read_and_clear_marker() -> str | None:
    """Return the last phase the installer reached and remove the note.

    None when there is none. Never raises, so callers can wire it into startup
    without try/except.
    """
    phase = (service_state.read(service_state.INSTALL_PHASE) or "").strip()
    if not phase:
        return None
    service_state.clear(service_state.INSTALL_PHASE)
    return phase
