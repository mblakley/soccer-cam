"""The Windows account the service runs as, and which folders it may use.

The service runs as ``NT SERVICE\\SoccerCamService``: an account Windows makes for
this one service, with no password and the rights of an ordinary user. It can use
only the folders its access list lets it, so the installer runs ``command`` below
(``SoccerCamService.exe --allow-service-account``) to add it to Soccer-Cam's own
folders before it moves the service to that account.

That command has administrator rights, and later runs of it happen in folders the
service can write. A service that was taken over must not be able to point it at
Windows' own files, so:

* folders named in config.ini, which the service can write, are looked at only
  before the service has this account; later only those an administrator recorded
  (``video_folder.py``);
* every change is made through an open handle, after checking that the handle is
  the file it was meant to be: not a link, not reached through one, and without a
  second name elsewhere (``opened_in_place``).

The person who installed Soccer-Cam gets the games in those folders the same way
(``game_files.py``).
"""

import contextlib
import logging
import os
import re
import sys
import uuid
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from video_grouper.utils import service_state

if TYPE_CHECKING:
    from video_grouper.utils.config import Config

logger = logging.getLogger(__name__)

SERVICE_NAME = "SoccerCamService"
ACCOUNT = rf"NT SERVICE\{SERVICE_NAME}"
# Windows derives it from the service's name ("sc showsid SoccerCamService"), so it
# is the same on every computer. installer.nsi names it too.
ACCOUNT_SID = "S-1-5-80-481381018-2484195316-2484281963-1208054232-3188436020"

MODIFY = 0x1301BF  # read, write and delete, not changing who may
# See the names in a folder and make new folders in it, and nothing else.
NEW_FOLDERS = 0x12008D
# What an account that runs a service belongs to: Everyone, Authenticated Users,
# Users, Service, All Services, Local, Console Logon, This Organization.
_ITS_GROUPS = {
    "S-1-1-0",
    "S-1-5-11",
    "S-1-5-32-545",
    "S-1-5-6",
    "S-1-5-80-0",
    "S-1-2-0",
    "S-1-2-1",
    "S-1-5-15",
}
_SERVICE = {ACCOUNT_SID, *_ITS_GROUPS}
_INHERIT_TO_FILES = 0x1
_INHERIT_TO_FOLDERS = 0x2
_INHERIT_ONLY = 0x8


class NotInPlace(OSError):
    """The path is a link, goes through one, or is another file's second name."""


# ---- Can the service save here? ---------------------------------------------


def cannot_save_in(folder: str | Path) -> str:
    """Why this program cannot save files in *folder*, for the person choosing it.
    "" when it can. Leaves nothing behind."""
    path = Path(folder)
    made: list[Path] = []
    try:
        make_folder(path, made)
        _save_something(path)
        return ""
    except OSError as exc:
        reason = exc.strerror or str(exc)
    finally:
        for parent in reversed(made):
            with contextlib.suppress(OSError):
                parent.rmdir()
    return f"Soccer-Cam can't save files in {path} ({reason})."


def make_folder(folder: Path, made: list[Path] | None = None) -> None:
    """Make *folder* and those above it. In a person's Videos the service may only
    make folders, so one it made there does not let it in until it adds itself, as
    its owner. Adds what it made to *made*, the top one first."""
    missing = [p for p in (folder, *folder.parents) if not p.exists()]
    for path in reversed(missing):
        path.mkdir()
        if made is not None:
            made.append(path)
        if sys.platform == "win32":
            try:
                _save_something(path)
            except PermissionError:
                let_itself_in(path)


def _save_something(folder: Path) -> None:
    # Not tempfile: on Windows it tries thousands of names when refused.
    trial = folder / f".soccer-cam-{uuid.uuid4().hex}.tmp"
    trial.touch(exist_ok=False)
    trial.unlink()


def let_itself_in(folder: Path) -> None:
    """Add the service's account to a folder this program made. Not through a
    handle, as elsewhere here: opening one asks for more than an owner has."""
    import pywintypes
    import win32security

    kind = win32security.DACL_SECURITY_INFORMATION
    try:
        descriptor = win32security.GetFileSecurity(str(folder), kind)
        entry = f"(A;OICI;{MODIFY:#x};;;{ACCOUNT_SID})"
        win32security.SetFileSecurity(str(folder), kind, _with(descriptor, entry))
    except pywintypes.error as exc:
        raise PermissionError(exc.winerror, exc.strerror, str(folder)) from exc


def account_may_save_in(folder: Path) -> bool:
    """Whether the service's account can use *folder*, seen from another account.
    True for a drive that keeps no access lists."""
    import pywintypes
    import win32security

    if not keeps_access_lists(folder):
        return True
    try:
        descriptor = win32security.GetNamedSecurityInfo(
            str(folder),
            win32security.SE_FILE_OBJECT,
            win32security.DACL_SECURITY_INFORMATION,
        )
    except pywintypes.error:
        return False
    return _list_allows(descriptor.GetSecurityDescriptorDacl(), is_folder=True)


# ---- The installer's command --------------------------------------------------


def command() -> int:
    """``SoccerCamService.exe --allow-service-account``, run by the installer before
    the service gets its account. Not 0 when the service must keep the account it
    has, because it could not reach its files under the limited one."""
    from video_grouper.utils import private_files, video_folder
    from video_grouper.utils.paths import get_shared_data_path

    service_state.clear(service_state.ACCOUNT_NOTE)
    try:
        _open_state_key()
        account = _account_now()
        data = get_shared_data_path()
        # A link in place of the folder itself could have been put there by any
        # Windows user; one above it only by an administrator.
        data = Path(os.path.realpath(data.parent)) / data.name
        if account is not None and account.lower() == ACCOUNT.lower():
            print(f"The service already runs as {ACCOUNT}")
            private_files.record_person(data)
            _give_games(data)
            video_folder.allow_recorded()
            return 0
        # Running as SYSTEM until now, or as an account someone chose for it: go by
        # the folders in config.ini, which the limited account could not write yet.
        folders = [] if account is None else _configured_folders(data / "config.ini")
        private_files.record_person(Path(folders[0]) if folders else data)
        problems = allow(data)
        for folder in folders:
            problems += allow(Path(os.path.realpath(folder)))
        video_folder.allow_recorded()
    except Exception as exc:  # pywin32 raises its own error type
        problems = [str(exc)]
    for problem in problems:
        print(problem)
    if problems:
        with contextlib.suppress(OSError):
            service_state.write(service_state.ACCOUNT_NOTE, " ".join(problems))
    return 1 if problems else 0


def forget_account() -> int:
    """``--forget-service-account``, run by the uninstaller: delete the profile
    folder Windows made for the account (C:\\Users\\SoccerCamService), and take back
    its right in the person's Videos folder."""
    import win32profile

    from video_grouper.utils import video_folder

    video_folder.close_videos()
    try:
        win32profile.DeleteProfile(ACCOUNT_SID)
    except Exception as exc:  # there is none, or it is still in use
        print(f"No profile deleted: {exc}")
    return 0


def _configured_folders(config_path: Path) -> list[str]:
    """The folders config.ini has the service write to."""
    from video_grouper.utils.config import load_config

    if not config_path.exists():
        return []
    return folders_in(load_config(config_path))


def folders_in(config: "Config") -> list[str]:
    """Where *config* has videos saved: new games, and finished ones."""
    folders = [config.storage.path, config.archive.path]
    folders += [team.archive_path for team in config.teams.values()]
    return list(dict.fromkeys(f.strip() for f in folders if f and f.strip()))


def _account_now() -> str | None:
    """The account the service is registered with; None when it is not installed."""
    import pywintypes
    import win32service
    import winerror

    manager = win32service.OpenSCManager(None, None, win32service.SC_MANAGER_CONNECT)
    try:
        service = win32service.OpenService(
            manager, SERVICE_NAME, win32service.SERVICE_QUERY_CONFIG
        )
        try:
            return str(win32service.QueryServiceConfig(service)[7])
        finally:
            win32service.CloseServiceHandle(service)
    except pywintypes.error as exc:
        if exc.winerror == winerror.ERROR_SERVICE_DOES_NOT_EXIST:
            return None
        raise
    finally:
        win32service.CloseServiceHandle(manager)


def _open_state_key() -> None:
    """Let the service set and clear values in its own key, and nothing else."""
    import winreg

    import win32security

    with winreg.CreateKeyEx(
        winreg.HKEY_LOCAL_MACHINE,
        service_state.KEY,
        0,
        winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
    ):
        pass
    access = winreg.KEY_READ | winreg.KEY_SET_VALUE
    descriptor = win32security.ConvertStringSecurityDescriptorToSecurityDescriptor(
        f"D:P(A;;KA;;;SY)(A;;KA;;;BA)(A;;KR;;;BU)(A;;{access:#x};;;{ACCOUNT_SID})",
        win32security.SDDL_REVISION_1,
    )
    win32security.SetNamedSecurityInfo(
        rf"MACHINE\{service_state.KEY}",
        win32security.SE_REGISTRY_KEY,
        win32security.DACL_SECURITY_INFORMATION
        | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
        None,
        None,
        descriptor.GetSecurityDescriptorDacl(),
        None,
    )


# ---- Giving the account access ------------------------------------------------


def allow(folder: Path) -> list[str]:
    """Let the service's account use *folder* and everything in it. Returns what
    went wrong with the folder itself; a file in it that cannot be changed is only
    reported. *folder* must have its links resolved."""
    import pywintypes

    if not keeps_access_lists(folder):
        return []  # a network drive or exFAT: the account changes nothing there
    if not folder.exists():
        return [f"{folder} is not there."]
    try:
        with opened_in_place(folder, folder) as handle:
            if allows(handle, is_folder=True):
                may_change = True
            else:
                may_change = not belongs_to_windows(folder)
                if may_change:
                    _add_account(handle, is_folder=True)
    except (OSError, pywintypes.error) as exc:
        return [f"{folder}: {exc}"]
    if not may_change:
        return [f"{folder} is not a folder to open to the service."]
    if not belongs_to_windows(folder):
        _allow_inside(folder)
        _give_games(folder)
    return []


def _give_games(folder: Path) -> None:
    from video_grouper.utils import game_files

    # The video folder Setup suggests is "storage" in the data folder.
    game_files.let_person_in([folder, folder / "storage"], everything=True)


def _allow_inside(folder: Path) -> None:
    import pywintypes

    try:
        entries = list(os.scandir(folder))
    except OSError as exc:
        print(f"{folder}: {exc}")
        return
    for entry in entries:
        path = Path(entry.path)
        try:
            with opened_in_place(path, path) as handle:
                is_folder = entry.is_dir(follow_symlinks=False)
                if not allows(handle, is_folder):
                    _add_account(handle, is_folder)
        except (OSError, pywintypes.error) as exc:
            print(f"{path}: {exc}")
            continue
        if is_folder:
            _allow_inside(path)


@contextlib.contextmanager
def opened_in_place(path: Path, expected: Path) -> Iterator[Any]:
    """A handle on *path* for changing who may use it, only when it really is the
    file at *expected*. The handle stays on that file whatever is done to the path
    meanwhile, so a check made on it holds for the change."""
    import ntsecuritycon
    import win32con
    import win32file

    handle = win32file.CreateFile(
        str(path),
        ntsecuritycon.READ_CONTROL
        | ntsecuritycon.WRITE_DAC
        | ntsecuritycon.FILE_READ_ATTRIBUTES,
        win32con.FILE_SHARE_READ
        | win32con.FILE_SHARE_WRITE
        | win32con.FILE_SHARE_DELETE,
        None,
        win32con.OPEN_EXISTING,
        win32con.FILE_FLAG_BACKUP_SEMANTICS | win32file.FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    try:
        info = win32file.GetFileInformationByHandle(handle)
        attributes, links = info[0], info[7]
        if attributes & win32con.FILE_ATTRIBUTE_REPARSE_POINT:
            raise NotInPlace(f"{path} is a link")
        if not attributes & win32con.FILE_ATTRIBUTE_DIRECTORY and links > 1:
            raise NotInPlace(f"{path} is another file's second name")
        real = win32file.GetFinalPathNameByHandle(handle, 0)
        if _plain(real) != _plain(str(expected)):
            raise NotInPlace(f"{path} is really {real}")
        yield handle
    finally:
        handle.Close()


def _plain(path: str) -> str:
    """For comparing: long names, no ``\\\\?\\`` in front, one case."""
    import pywintypes
    import win32api

    path = path.removeprefix("\\\\?\\")
    with contextlib.suppress(pywintypes.error):
        path = win32api.GetLongPathName(path)
    return os.path.normcase(os.path.normpath(path))


def keeps_access_lists(folder: Path) -> bool:
    import pywintypes
    import win32api
    import win32file

    drive = folder.drive
    if drive.startswith("\\\\"):
        return False
    if win32file.GetDriveType(drive + "\\") == win32file.DRIVE_REMOTE:
        return False
    try:
        flags = win32api.GetVolumeInformation(drive + "\\")[3]
    except pywintypes.error:
        return True  # an absent drive: allow() reports the missing folder
    return bool(flags & 0x8)  # FILE_PERSISTENT_ACLS


def belongs_to_windows(folder: Path) -> bool:
    """A drive's top folder, a folder shared by all programs or users, or one with
    programs in it: never opened up, however it came to be configured."""
    folder = Path(os.path.normcase(folder))
    if folder == Path(folder.anchor):
        return True

    def known(variable: str, default: str) -> Path:
        value = os.path.realpath(os.environ.get(variable) or default)
        return Path(os.path.normcase(value))

    windows = known("SystemRoot", r"C:\Windows")
    programs = known("ProgramFiles", r"C:\Program Files")
    programs_x86 = known("ProgramFiles(x86)", r"C:\Program Files (x86)")
    if any(folder.is_relative_to(p) for p in (windows, programs, programs_x86)):
        return True
    users = known("PUBLIC", r"C:\Users\Public").parent
    shared = known("ProgramData", r"C:\ProgramData")
    return folder in (users, shared) or folder.parent == users


def allows(
    handle: Any,
    is_folder: bool,
    who: Collection[str] = _SERVICE,
    rights: int = MODIFY,
) -> bool:
    """Whether an account, by it or by its groups (*who*), already has *rights* (the
    service's: to read, write and delete), and, in a folder, to whatever is added
    later."""
    import win32security

    descriptor = win32security.GetKernelObjectSecurity(
        handle, win32security.DACL_SECURITY_INFORMATION
    )
    return _list_allows(descriptor.GetSecurityDescriptorDacl(), is_folder, who, rights)


def _list_allows(
    dacl: Any,
    is_folder: bool,
    who: Collection[str] = _SERVICE,
    rights: int = MODIFY,
) -> bool:
    if dacl is None:  # no list: open to all
        return True
    aces = [dacl.GetAce(i) for i in range(dacl.GetAceCount())]
    if not _granted([a for a in aces if not a[0][1] & _INHERIT_ONLY], who, rights):
        return False
    both = _INHERIT_TO_FILES | _INHERIT_TO_FOLDERS
    later = [a for a in aces if a[0][1] & both == both]
    return not is_folder or _granted(later, who, rights)


def _granted(aces: list[Any], who: Collection[str], rights: int) -> bool:
    import win32security

    allowed = denied = 0
    for ace in aces:
        kind, mask = ace[0][0], ace[1]
        if win32security.ConvertSidToStringSid(ace[-1]) not in who:
            continue
        if kind == win32security.ACCESS_ALLOWED_ACE_TYPE:
            allowed |= mask & ~denied
        elif kind == win32security.ACCESS_DENIED_ACE_TYPE:
            denied |= mask & ~allowed
    full = 0x10000000  # GENERIC_ALL, as in a list for what is added later
    return bool(allowed & full) or allowed & rights == rights


def _add_account(handle: Any, is_folder: bool) -> None:
    inherited = "OICI" if is_folder else ""
    add_entry(handle, f"(A;{inherited};{MODIFY:#x};;;{ACCOUNT_SID})")


def add_entry(handle: Any, entry: str) -> None:
    """Add an account to one access list, keeping the rest of it. The files inside
    a folder are not touched (Windows would follow links to reach them)."""
    import win32security

    kind = win32security.DACL_SECURITY_INFORMATION
    descriptor = win32security.GetKernelObjectSecurity(handle, kind)
    win32security.SetKernelObjectSecurity(handle, kind, _with(descriptor, entry))


def _with(descriptor: Any, entry: str) -> Any:
    """The access list with one more entry, and the rest of it kept."""
    import win32security

    text = win32security.ConvertSecurityDescriptorToStringSecurityDescriptor(
        descriptor,
        win32security.SDDL_REVISION_1,
        win32security.DACL_SECURITY_INFORMATION,
    )
    # Windows wants a file's own entries before those it inherits.
    inherited = re.search(r"\([^;()]*;[A-Z]*ID[A-Z]*;", text)
    at = inherited.start() if inherited else len(text)
    changed = win32security.ConvertStringSecurityDescriptorToSecurityDescriptor(
        text[:at] + entry + text[at:], win32security.SDDL_REVISION_1
    )
    if changed.GetSecurityDescriptorControl()[0] & 0x400:  # SE_DACL_AUTO_INHERITED
        changed.SetSecurityDescriptorControl(0x500, 0x500)  # keep it
    return changed


def allow_new_folders(folder: Path, allowed: bool = True) -> None:
    """Let the account make folders in *folder*, or no longer: the entry is for this
    folder alone, not for what is in it. Raises what went wrong."""
    import win32security

    if not keeps_access_lists(folder):
        return
    kind = win32security.DACL_SECURITY_INFORMATION
    with opened_in_place(folder, folder) as handle:
        descriptor = win32security.GetKernelObjectSecurity(handle, kind)
        dacl = descriptor.GetSecurityDescriptorDacl()
        if dacl is None:  # no list: open to all
            return
        ours = [
            i
            for i in range(dacl.GetAceCount())
            if dacl.GetAce(i)[:2] == ((0, 0), NEW_FOLDERS)
            and win32security.ConvertSidToStringSid(dacl.GetAce(i)[2]) == ACCOUNT_SID
        ]
        if bool(ours) == allowed:
            return
        if allowed:
            entry = f"(A;;{NEW_FOLDERS:#x};;;{ACCOUNT_SID})"
            descriptor = _with(descriptor, entry)
        else:
            for i in reversed(ours):
                dacl.DeleteAce(i)
            descriptor.SetSecurityDescriptorDacl(True, dacl, False)
            descriptor.SetSecurityDescriptorControl(0x500, 0x500)
        win32security.SetKernelObjectSecurity(handle, kind, descriptor)


def warn_if_unlimited() -> None:
    """Log it when the service still has full control of the computer."""
    if sys.platform != "win32":
        return
    from video_grouper.utils.private_files import SYSTEM, _process_user

    if _process_user() == SYSTEM:
        logger.warning(
            "The service runs as SYSTEM, with full control of this computer, not "
            "under its own account. Run the Soccer-Cam installer again. %s",
            service_state.read(service_state.ACCOUNT_NOTE) or "",
        )
