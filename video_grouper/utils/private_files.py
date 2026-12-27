"""Keep files that hold a password or a sign-in readable only by their owners.

``config.ini`` holds the camera password and the sign-in files let their reader
act as the account. Files made under ``C:\\ProgramData`` can be read by every
Windows user, and on Linux a new file is usually readable by everyone.

On Windows these files are limited to SYSTEM, administrators, the account the
service runs as and the person who installed Soccer-Cam (the tray runs as them).
The installer has that person recorded (``--protect-files``, ``command`` below); it
runs with administrator rights in folders the service can write, so there each file
is changed only where it really is (``service_access.opened_in_place``).
On Linux they get mode 0600 and keep their owner.

Access someone gave on purpose is kept: only a file that everybody can read is
changed, and a rewritten file keeps the access list or mode it had.
"""

import contextlib
import logging
import os
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from video_grouper.utils import service_state

logger = logging.getLogger(__name__)

SYSTEM = "S-1-5-18"
ADMINISTRATORS = "S-1-5-32-544"
SERVICE_NAME = "SoccerCamService"
REGISTRY_KEY = r"Software\SoccerCam"
REGISTRY_VALUE = "WindowsUser"

# Everyone, Anonymous, Network, Interactive, Authenticated Users, console and local
# logons, Users, Guests, and all apps.
_EVERYBODY = {
    "S-1-1-0",
    "S-1-5-7",
    "S-1-5-2",
    "S-1-5-4",
    "S-1-5-11",
    "S-1-2-0",
    "S-1-2-1",
    "S-1-5-32-545",
    "S-1-5-32-546",
    "S-1-15-2-1",
}
_FULL = 0x1F01FF
_MODIFY = 0x1301BF  # read, write and delete, not changing who may
_READS = 0x1 | 0x10000000 | 0x80000000  # FILE_READ_DATA, GENERIC_ALL, GENERIC_READ

REPLACE_TRIES = 5
_said: set[str] = set()


def _say_once(message: str) -> None:
    if message not in _said:
        _said.add(message)
        logger.warning(message)


def write_private(path: str | Path, content: str | bytes) -> None:
    """Write *path* whole, never readable by everybody on the way.

    Written beside it and moved into place, so a crash or a reader never sees half
    a file. If it cannot be replaced (another program holds it open, or it is
    mounted into a container on its own) it is written in place.
    """
    path = Path(os.path.realpath(path))
    if isinstance(content, str):
        content = content.replace("\n", os.linesep).encode("utf-8")
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        keeps_owner = _create_private(temporary, path)
        temporary.write_bytes(content)
        if not keeps_owner and os.access(path, os.W_OK):
            raise OSError("another user's file")
        for _ in range(REPLACE_TRIES):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                time.sleep(0.1)
            except OSError:
                break
        logger.warning("%s could not be replaced; writing it in place", path)
    except OSError as exc:
        # A folder we may not add files to, or a file that would change owner.
        logger.debug("Writing %s in place: %s", path, exc)
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
    restrict(path)
    path.write_bytes(content)
    restrict(path)


def can_read(path: Path) -> bool:
    """False for a file this user may not open. (``os.access`` does not look at
    the access list on Windows.)"""
    try:
        with path.open("rb"):
            return True
    except PermissionError:
        return False
    except OSError:  # missing, or something the reader should report
        return True


def restrict(path: Path, *, installing: bool = False) -> bool:
    """Limit *path* if everybody can read it, or, when ``installing``, if the person
    installing cannot. False when that is not possible yet. A file that is missing
    needs nothing."""
    try:
        if sys.platform == "win32":
            return _restrict_windows(path, installing)
        _restrict_posix(path)
    except FileNotFoundError:
        pass
    except Exception as exc:  # pywin32 raises its own error type
        _say_once(f"Could not limit who can read {path}: {exc}")
    return True


def saved_files(config_path: Path, storage_path: str | Path) -> Iterator[Path]:
    """The files that hold a password or a sign-in, where they exist."""
    storage = Path(storage_path)
    for found in sorted(config_path.parent.glob("config.ini*")):
        if found.suffix != ".lock":
            yield found
    yield from sorted((storage / "ttt").glob("tokens*.json"))
    for service in ("youtube", "google_drive"):
        yield storage / service / "token.json"
        yield storage / service / "client_secret.json"
    yield storage / "worker_state.json"
    yield storage / "workers" / "registry.json"


def protect_saved_files(
    config_path: Path, storage_path: str | Path, *, installing: bool = False
) -> bool:
    """Limit every saved password and sign-in file. False when it is not known yet
    who uses Soccer-Cam on this computer, so nothing was changed."""
    if sys.platform == "win32" and _allowed() is None:
        user = _tray_user(Path(storage_path)) or _signed_in_user()
        if user is None:
            _say_once("Saved passwords: waiting for someone to sign in to Windows")
            return False
        _record_user(user)
    done = True
    for file in saved_files(config_path, storage_path):
        done = restrict(file, installing=installing) and done
    return done


def command() -> int:
    """``SoccerCamService.exe --protect-files``, run by the installer: record who
    is installing, and limit the files an earlier version left."""
    from video_grouper.utils.config import load_config
    from video_grouper.utils.paths import get_shared_data_path

    config_path = get_shared_data_path() / "config.ini"
    storage: str | Path = config_path.parent
    try:
        if config_path.exists():
            storage = load_config(config_path).storage.path or storage
    except Exception as exc:
        print(f"Could not read {config_path}: {exc}")
    record_person(Path(storage))
    done = protect_saved_files(config_path, storage, installing=True)
    print("Saved passwords are private" if done else "No Windows user known yet")
    return 0


def record_person(storage: Path) -> None:
    """Record who is installing. An update runs without a desktop, and keeps the
    person recorded before."""
    if sys.platform != "win32":
        return
    person = _desktop_user()
    if person is None and _recorded_user() is None:
        person = _tray_user(storage) or _signed_in_user()
    if person:
        _record_user(person)


# ---- Linux and Docker -------------------------------------------------------


def _create_private(temporary: Path, target: Path) -> bool:
    """Make *temporary* empty, with the access *target* has or should have. False
    when *target* belongs to someone we cannot give it to."""
    if sys.platform == "win32":
        _create_private_windows(temporary, target)
        return True
    os.close(os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    old = target.stat() if target.exists() else None
    uid, gid = _owner(target, old or temporary.stat())
    with contextlib.suppress(OSError):
        os.chown(temporary, uid, gid)
    if old is not None and not old.st_mode & 0o007:
        temporary.chmod(old.st_mode & 0o777)
    return old is None or temporary.stat().st_uid == uid


def _owner(path: Path, now: os.stat_result) -> tuple[int, int]:
    """Who *path* should belong to. A container runs as root: a file of root's in a
    folder mounted from someone goes to them, who could not read it otherwise."""
    if _is_root() and now.st_uid == 0:
        folder = path.parent.stat()
        return folder.st_uid, folder.st_gid
    return now.st_uid, now.st_gid


def _is_root() -> bool:
    return hasattr(os, "geteuid") and os.geteuid() == 0


def _restrict_posix(path: Path) -> None:
    if sys.platform == "win32":  # for mypy, which knows no chown there
        return
    now = path.stat()
    if not now.st_mode & 0o007:
        return
    with contextlib.suppress(OSError):
        os.chown(path, *_owner(path, now))
    path.chmod(0o600)
    if path.stat().st_mode & 0o007:
        _say_once(f"{path.parent} does not keep file permissions; {path.name} is open")


# ---- Windows ----------------------------------------------------------------


def _is_person(sid: str | None) -> bool:
    return bool(sid) and str(sid).startswith(("S-1-5-21-", "S-1-12-1-"))


def _allowed() -> list[str] | None:
    """Who may read the files; None while the person using them is not known."""
    me = _process_user()
    people = [me, _recorded_user()]
    if not any(_is_person(sid) for sid in people):
        return None
    everyone = [SYSTEM, ADMINISTRATORS, _service_account(), *people]
    return list(dict.fromkeys(sid for sid in everyone if sid))


def _on_this_computer(path: Path) -> bool:
    """False for a network drive: this computer's accounts mean nothing there."""
    import win32file

    drive = path.resolve().drive
    return not drive.startswith("\\\\") and (
        win32file.GetDriveType(drive + "\\") != win32file.DRIVE_REMOTE
    )


def _descriptor(allowed: list[str]) -> Any:
    import win32security

    access = "".join(
        f"(A;;{_FULL if sid in (SYSTEM, ADMINISTRATORS) else _MODIFY:#x};;;{sid})"
        for sid in allowed
    )
    # P: nothing is inherited from the folder.
    return win32security.ConvertStringSecurityDescriptorToSecurityDescriptor(
        f"D:P{access}", win32security.SDDL_REVISION_1
    )


def _current(path: Path) -> Any:
    import win32security

    return win32security.GetNamedSecurityInfo(
        str(path),
        win32security.SE_FILE_OBJECT,
        win32security.DACL_SECURITY_INFORMATION,
    )


def _readers(descriptor: Any) -> set[str]:
    """Everyone the access list lets read."""
    import win32security

    dacl = descriptor.GetSecurityDescriptorDacl()
    if dacl is None:  # no list: open to all
        return {"S-1-1-0"}
    aces = [dacl.GetAce(i) for i in range(dacl.GetAceCount())]
    return {
        win32security.ConvertSidToStringSid(ace[-1])
        for ace in aces
        if ace[0][0] == win32security.ACCESS_ALLOWED_ACE_TYPE and ace[1] & _READS
    }


def _everybody_reads(descriptor: Any) -> bool:
    return any(
        # -513, -514: the users and guests of a domain.
        sid in _EVERYBODY or (_is_person(sid) and sid.endswith(("-513", "-514")))
        for sid in _readers(descriptor)
    )


def _create_private_windows(temporary: Path, target: Path) -> None:
    import pywintypes
    import win32con
    import win32file

    descriptor = None
    if _on_this_computer(target.parent):
        try:
            if target.exists():
                descriptor = _current(target)
            if descriptor is None or _everybody_reads(descriptor):
                allowed = _allowed()
                descriptor = _descriptor(allowed) if allowed else None
        except pywintypes.error as exc:
            _say_once(f"Could not limit who can read {target}: {exc}")
            descriptor = None
    attributes = None
    if descriptor is not None:
        import win32security

        descriptor.SetSecurityDescriptorControl(
            win32security.SE_DACL_PROTECTED, win32security.SE_DACL_PROTECTED
        )
        attributes = pywintypes.SECURITY_ATTRIBUTES()
        attributes.SECURITY_DESCRIPTOR = descriptor
    try:
        # Private from the start: nobody can open it before it is limited.
        win32file.CreateFile(
            str(temporary),
            win32con.GENERIC_WRITE,
            0,
            attributes,
            win32con.CREATE_NEW,
            win32con.FILE_ATTRIBUTE_NORMAL,
            None,
        ).Close()
    except pywintypes.error as exc:
        raise OSError(exc.winerror, exc.strerror, str(temporary)) from exc


def _restrict_windows(path: Path, installing: bool) -> bool:
    if not path.exists() or not _on_this_computer(path):
        return True
    if not installing:
        return _limit(path, _current(path), installing)
    import win32security

    from video_grouper.utils.service_access import opened_in_place

    with opened_in_place(path, path) as handle:
        current = win32security.GetSecurityInfo(
            handle,
            win32security.SE_FILE_OBJECT,
            win32security.DACL_SECURITY_INFORMATION,
        )
        return _limit(path, current, installing, handle)


def _limit(path: Path, current: Any, installing: bool, handle: Any = None) -> bool:
    """Set the access list of *handle*, or of *path* without one, when it has to be."""
    import win32security

    if not installing and not _everybody_reads(current):
        return True
    allowed = _allowed()
    if allowed is None:
        return False
    if not _everybody_reads(current) and _readers(current).issuperset(allowed):
        return True
    change: Any = win32security.SetNamedSecurityInfo
    if handle is not None:
        change = win32security.SetSecurityInfo
    change(
        str(path) if handle is None else handle,
        win32security.SE_FILE_OBJECT,
        win32security.DACL_SECURITY_INFORMATION
        | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
        None,
        None,
        _descriptor(allowed).GetSecurityDescriptorDacl(),
        None,
    )
    logger.info("%s is now private", path)
    return True


def _process_user() -> str:
    import win32api
    import win32security

    token = win32security.OpenProcessToken(
        win32api.GetCurrentProcess(), win32security.TOKEN_QUERY
    )
    return _token_user(token)


def _token_user(token: Any) -> str:
    import win32security

    return win32security.ConvertSidToStringSid(
        win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    )


def _service_account() -> str | None:
    """The account the service was set to run as, unless it is SYSTEM."""
    import win32security
    import win32service

    try:
        manager = win32service.OpenSCManager(
            None, None, win32service.SC_MANAGER_CONNECT
        )
        try:
            service = win32service.OpenService(
                manager, SERVICE_NAME, win32service.SERVICE_QUERY_CONFIG
            )
            try:
                name = win32service.QueryServiceConfig(service)[7]
            finally:
                win32service.CloseServiceHandle(service)
        finally:
            win32service.CloseServiceHandle(manager)
        if not name or name.lower() == "localsystem":
            return None
        if name.startswith(".\\"):
            name = name[2:]
        return win32security.ConvertSidToStringSid(
            win32security.LookupAccountName(None, name)[0]
        )
    except Exception as exc:  # not installed (running from source)
        logger.debug("No service account: %s", exc)
        return None


def _recorded_user() -> str | None:
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            REGISTRY_KEY,
            0,
            winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        ) as key:
            sid = str(winreg.QueryValueEx(key, REGISTRY_VALUE)[0])
    except OSError:
        sid = ""
    if _is_person(sid):
        return sid
    # Found out by the service. It may read the files anyway, so naming someone
    # who may too gives it nothing.
    noted = service_state.read(service_state.WINDOWS_USER)
    return noted if _is_person(noted) else None


def _record_user(sid: str) -> None:
    import winreg

    try:
        with winreg.CreateKeyEx(
            winreg.HKEY_LOCAL_MACHINE,
            REGISTRY_KEY,
            0,
            winreg.KEY_SET_VALUE | winreg.KEY_WOW64_64KEY,
        ) as key:
            winreg.SetValueEx(key, REGISTRY_VALUE, 0, winreg.REG_SZ, sid)
        return
    except PermissionError:
        pass  # the service's own account may only leave a note
    except OSError as exc:
        _say_once(f"Could not record who uses Soccer-Cam on this computer: {exc}")
        return
    try:
        service_state.write(service_state.WINDOWS_USER, sid)
    except OSError as exc:
        _say_once(f"Could not record who uses Soccer-Cam on this computer: {exc}")


def _session_user(session: int) -> str | None:
    """Who is signed in to a Windows session (not who a program is run as: an
    installer may run under another, administrator account)."""
    import win32security
    import win32ts

    try:
        name = win32ts.WTSQuerySessionInformation(0, session, win32ts.WTSUserName)
        domain = win32ts.WTSQuerySessionInformation(0, session, win32ts.WTSDomainName)
        if not name:
            return None
        found, _, _ = win32security.LookupAccountName(None, f"{domain}\\{name}")
        sid = win32security.ConvertSidToStringSid(found)
        if _is_person(sid):
            return sid
    except Exception as exc:
        logger.debug("Could not look up the user of session %s: %s", session, exc)
    try:
        return _token_user(win32ts.WTSQueryUserToken(session))  # SYSTEM only
    except Exception:
        return None


def _desktop_user() -> str | None:
    """Who is signed in to the desktop this program runs on; None without one."""
    import win32ts

    session = win32ts.ProcessIdToSessionId(os.getpid())
    if session == 0:  # services
        return None
    user = _session_user(session) or _process_user()
    return user if _is_person(user) else None


def _signed_in_user() -> str | None:
    import win32ts

    try:
        for session in win32ts.WTSEnumerateSessions(0):
            if session["State"] == win32ts.WTSActive:
                user = _session_user(session["SessionId"])
                if _is_person(user):
                    return user
    except Exception as exc:
        logger.debug("Could not list who is signed in: %s", exc)
    return None


def _tray_user(storage: Path) -> str | None:
    """Who the tray has run as: the owner of its log. For an install made before
    the installer recorded the person."""
    import win32security

    log = storage / "logs" / "video_grouper_tray.log"
    try:
        if not log.exists() or not _on_this_computer(log):
            return None
        owner = win32security.GetNamedSecurityInfo(
            str(log),
            win32security.SE_FILE_OBJECT,
            win32security.OWNER_SECURITY_INFORMATION,
        ).GetSecurityDescriptorOwner()
        # A disk from another computer has owners this one does not know.
        win32security.LookupAccountSid(None, owner)
        sid = win32security.ConvertSidToStringSid(owner)
        return sid if _is_person(sid) else None
    except Exception as exc:
        logger.debug("Could not tell who runs the tray: %s", exc)
        return None
