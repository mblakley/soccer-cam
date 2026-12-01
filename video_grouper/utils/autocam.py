"""AutoCam activation and output checks shared by the service and tray."""

import logging
import os
import subprocess
from collections.abc import Callable

logger = logging.getLogger(__name__)

# AutoCam's activation lives per Windows profile, not per machine.
_LICENCE_FILENAME = "licence.txt"  # vendor's spelling
_ACTIVATE_TIMEOUT_SECONDS = 120


def _profile_licence_path() -> str:
    """Where AutoCam keeps this profile's activation."""
    local_app_data = os.environ.get("LOCALAPPDATA") or os.path.expanduser(
        r"~\AppData\Local"
    )
    return os.path.join(local_app_data, "Once", _LICENCE_FILENAME)


def _autocam_cli_path(executable: str | None) -> str | None:
    """Locate AutocamCLI.exe next to the configured front-end.

    Activation is a CLI verb, so it works regardless of whether the render
    itself is driven through the GUI or the CLI.
    """
    if not executable:
        return None
    candidate = os.path.join(os.path.dirname(executable), "AutocamCLI.exe")
    return candidate if os.path.isfile(candidate) else None


def ensure_autocam_licence(
    executable: str | None,
    license_key: str,
    *,
    cli_path: str | None = None,
    activate: Callable[[list[str], float], subprocess.CompletedProcess[str]]
    | None = None,
) -> bool:
    """Activate AutoCam for the *current* Windows profile if it isn't already.

    Returns True when the profile ends up licensed (or was already), False
    when activation was needed, attempted and failed.

    Deliberately a no-op when no key is configured: existing installs where
    the operator activated AutoCam by hand keep working untouched. The
    reason this exists at all is that ``licence.txt`` is per-profile, so the
    account that renders has to be the account that activated -- which is
    invisible and surprising when the renderer is a service account rather
    than the desktop user who bought the licence.
    """
    if not license_key:
        return True
    licence_path = _profile_licence_path()
    if os.path.isfile(licence_path):
        logger.debug("AutoCam already activated for this profile (%s)", licence_path)
        return True
    cli = cli_path or _autocam_cli_path(executable)
    if cli is None:
        logger.error(
            "AutoCam licence key is configured but AutocamCLI.exe was not found "
            "next to %r; cannot activate this profile.",
            executable,
        )
        return False
    logger.info("Activating AutoCam for this profile using the configured key")
    try:
        args = [cli, "activate", license_key]
        result = (
            activate(args, _ACTIVATE_TIMEOUT_SECONDS)
            if activate
            else subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=_ACTIVATE_TIMEOUT_SECONDS,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("AutoCam activation could not be run (%s)", type(exc).__name__)
        return False
    # Never log the key itself; the vendor echoes it in some messages.
    stdout = (result.stdout or "").replace(license_key, "***")
    stderr = (result.stderr or "").replace(license_key, "***")
    if result.returncode == 0 and os.path.isfile(licence_path):
        logger.info("AutoCam activated for this profile: %s", licence_path)
        return True
    logger.error(
        "AutoCam activation failed (exit=%s). Renders from this account will "
        "be watermarked. stdout=%r stderr=%r",
        result.returncode,
        stdout.strip(),
        stderr.strip(),
    )
    return False


def _mp4_has_moov_atom(path: str) -> bool:
    """Walk top-level MP4 boxes looking for the 'moov' atom.

    A clean AutoCam exit writes ftyp + ... + moov + mdat (or with
    movflags=faststart, ftyp + moov + mdat). A mid-write or truncated
    output has the ftyp box but no moov -- the same shape as the 15.5 MB
    file produced 2026-06-01 that v0.4.10 wrongly marked
    ball_tracking_complete.

    Pure-Python so the tray binary doesn't need PyAV bundled (v0.4.11
    shipped with PyAV in the validator but av.open isn't reachable from
    the tray PyInstaller bundle -- AttributeError on av.open at runtime
    fed the broad exception handler and produced the right verdict for
    the wrong reason).

    Returns False on any I/O error or malformed box header.
    """
    try:
        with open(path, "rb") as f:
            while True:
                header = f.read(8)
                if len(header) < 8:
                    return False
                size = int.from_bytes(header[:4], "big")
                box_type = header[4:8]
                if box_type == b"moov":
                    return True
                if size == 1:
                    # 'largesize' extension box: real size is the next 8 bytes.
                    ext = f.read(8)
                    if len(ext) < 8:
                        return False
                    size = int.from_bytes(ext, "big")
                    skip = size - 16
                elif size == 0:
                    # Box extends to EOF -- no further boxes, so no moov.
                    return False
                else:
                    skip = size - 8
                if skip < 0:
                    return False
                f.seek(skip, 1)
    except OSError:
        return False
