"""Small notes the installer and the Windows service leave each other.

They are values of ``HKLM\\Software\\SoccerCam\\ServiceState``. The service runs
under a limited account, which cannot write the rest of ``HKLM``; the installer
lets it write this one key (``utils/service_access.py``). So a program with
administrator rights must never act on what it reads here as if it were trusted:
where Soccer-Cam is installed and where its data is stay in the key above, which
only administrators can write.
"""

import logging
import sys

logger = logging.getLogger(__name__)

KEY = r"Software\SoccerCam\ServiceState"

INSTALL_PHASE = "InstallPhase"  # how far the last installer run got
UPDATE_CHOICE = "AutoUpdateChoice"  # the answer from the installer's privacy page
WINDOWS_USER = "WindowsUser"  # who uses Soccer-Cam, when the service found out
ACCOUNT_NOTE = "AccountNote"  # why the service could not get its limited account
STORAGE_IN_USE = "StorageInUse"  # the video folder the service used last
# How far each camera was downloaded, for when the video folder's drive is gone.
CAMERA_PROGRESS = "CameraProgress"


def read(name: str) -> str | None:
    """The note, or None: not there, not readable, or not Windows."""
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, KEY, 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY
        ) as key:
            return str(winreg.QueryValueEx(key, name)[0])
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.error("Could not read %s from the registry: %s", name, exc)
        return None


def write(name: str, value: str) -> None:
    """Leave a note. Raises OSError when it cannot be written."""
    if sys.platform != "win32":
        return
    import winreg

    # OpenKey, not CreateKey: the service may set values but not make keys.
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, KEY, 0, winreg.KEY_SET_VALUE | winreg.KEY_WOW64_64KEY
    ) as key:
        winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)


def clear(name: str) -> None:
    """Remove a note. Never raises."""
    if sys.platform != "win32":
        return
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            KEY,
            0,
            winreg.KEY_SET_VALUE | winreg.KEY_WOW64_64KEY,
        ) as key:
            winreg.DeleteValue(key, name)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not clear %s in the registry: %s", name, exc)
