"""One supervised try of ``--allow-folder``; never part of a release.

Opens the folder as the released command does, then lets the service's account write in
it through a short Windows task, and in a second folder that stays closed. Puts back the
registry value and removes the task whatever happens. The installed service isn't used.
"""

import base64
import json
import os
import subprocess
import time
import winreg
from pathlib import Path
from typing import Any

from video_grouper.utils import service_access, video_folder

TASK = "SoccerCamFolderTry"
FAIL_AT = os.environ.get("FOLDER_TRY_FAIL_AT", "")

REGISTER = r"""
$ErrorActionPreference = 'Stop'
$cmd = '/d /c "whoami /user /groups /fo csv > "{open}\who.txt" 2>&1 & echo written> "{open}\written.txt" & echo written> "{closed}\written.txt""'
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\cmd.exe" -Argument $cmd
$principal = New-ScheduledTaskPrincipal -UserId '{account}' -LogonType ServiceAccount -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(-1)
$trigger.EndBoundary = (Get-Date).AddMinutes({minutes}).ToString('s')
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 1) -DeleteExpiredTaskAfter (New-TimeSpan) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName '{task}' -Action $action -Principal $principal -Trigger $trigger -Settings $settings -Force | Out-Null
"""


def powershell(script: str) -> str:
    encoded = base64.b64encode(script.encode("utf-16-le")).decode()
    done = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
        # Not another PowerShell's modules, from whoever started this program.
        env={k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"},
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if done.returncode:
        raise RuntimeError(done.stderr[-1500:])
    return done.stdout.strip()


def register(opened: Path, closed: Path, minutes: float = 5) -> None:
    script = REGISTER
    for name, value in (
        ("open", opened),
        ("closed", closed),
        ("account", service_access.ACCOUNT),
        ("minutes", minutes),
        ("task", TASK),
    ):
        script = script.replace("{" + name + "}", str(value))
    powershell(script)


def unregister() -> None:
    powershell(
        f"Get-ScheduledTask -TaskName '{TASK}' -ErrorAction SilentlyContinue | "
        "Unregister-ScheduledTask -Confirm:$false"
    )


def task_is_there() -> bool:
    return bool(
        powershell(
            f"(Get-ScheduledTask -TaskName '{TASK}' -ErrorAction SilentlyContinue).TaskName; exit 0"
        )
    )


def _key(access: int) -> winreg.HKEYType:
    return winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        video_folder.KEY,
        0,
        access | winreg.KEY_WOW64_64KEY,
    )


def read_value(name: str) -> tuple[Any, int] | None:
    with _key(winreg.KEY_READ) as key:
        try:
            return winreg.QueryValueEx(key, name)
        except FileNotFoundError:
            return None


def put_back(name: str, before: tuple[Any, int] | None) -> None:
    with _key(winreg.KEY_SET_VALUE) as key:
        if before is not None:
            winreg.SetValueEx(key, name, 0, before[1], before[0])
            return
        try:
            winreg.DeleteValue(key, name)
        except FileNotFoundError:
            pass


def owner(path: Path) -> str:
    import win32security

    descriptor = win32security.GetFileSecurity(
        str(path), win32security.OWNER_SECURITY_INFORMATION
    )
    name, domain, _ = win32security.LookupAccountSid(
        None, descriptor.GetSecurityDescriptorOwner()
    )
    return f"{domain}\\{name}"


def probe(opened: Path, closed: Path) -> dict[str, object]:
    register(opened, closed)
    if FAIL_AT == "task":
        raise RuntimeError("made to fail with the task registered")
    powershell(f"Start-ScheduledTask -TaskName '{TASK}'")
    deadline = time.monotonic() + 45
    state = ""
    while time.monotonic() < deadline:
        time.sleep(1)
        state = powershell(f"(Get-ScheduledTask -TaskName '{TASK}').State")
        if state != "Running" and (opened / "who.txt").exists():
            break
    who, written = opened / "who.txt", opened / "written.txt"
    return {
        "state": state,
        "last_result": powershell(
            f"(Get-ScheduledTaskInfo -TaskName '{TASK}').LastTaskResult"
        ),
        "who": who.read_text(errors="replace") if who.exists() else None,
        "written": written.exists(),
        "owner": owner(written) if written.exists() else None,
        "written_in_closed_folder": (closed / "written.txt").exists(),
    }


def command(arguments: list[str]) -> int:
    folder = Path(arguments[2])
    closed = folder.parent / "closed"
    report = folder.parent / "result.json"
    name = video_folder._VALUES[arguments[1]]
    before = read_value(name)
    result: dict[str, object] = {"value_before": before}
    # Should this program be killed: what to put back.
    report.write_text(json.dumps(result), encoding="utf-8")
    code = video_folder.FAILED
    try:
        if not closed.is_dir():
            raise RuntimeError(f"{closed} is missing")
        code = video_folder.command(arguments)
        result.update(code=code, value_during=read_value(name))
        if FAIL_AT == "folder":
            raise RuntimeError("made to fail after opening the folder")
        if code == video_folder.DONE:
            result.update(probe(folder, closed))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for step in (unregister, lambda: put_back(name, before)):
            try:
                step()
            except Exception as exc:
                result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        result["value_after"] = read_value(name)
        result["task_left"] = task_is_there()
        report.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return code
