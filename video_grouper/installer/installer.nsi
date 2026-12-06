!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"

; Version information - only define if not passed from command line
!ifndef VERSION
    !define VERSION "0.0.0"
!endif
!ifndef BUILD_NUMBER
    !define BUILD_NUMBER "0"
!endif
!define FULL_VERSION "${VERSION}.${BUILD_NUMBER}"

; Application information
!define APPNAME "SoccerCam"
; APPNAME is the identifier (folders, registry, service); DISPLAYNAME is
; what people read.
!define DISPLAYNAME "Soccer-Cam"
!define COMPANYNAME "Soccer-Cam"
!define DESCRIPTION "Soccer-Cam Service and Tray Agent"
!define TRAY_TASK_NAME "SoccerCamTrayLaunch"
; Per-machine state path. Service main.py falls back here when
; HKLM\Software\SoccerCam\StoragePath is unset, and the
; auto-upgrade phase marker lives here so the post-upgrade service
; can read what NSIS reached on its way through.
!define STORAGE_PATH "$APPDATA\${APPNAME}"
!define NSIS_PHASE_FILE "${STORAGE_PATH}\update\nsis-phase.txt"

; Code signing needs the uninstaller as a file before the installer that
; carries it is built, so a signed release compiles this script twice:
;   1. /DUNINSTALLER_OUT=<path>    copies the generated uninstaller to <path>
;   2. /DSIGNED_UNINSTALLER=<path> packs that file, once signed, in place of
;                                  the one NSIS would generate
; Neither is defined in an ordinary build. See docs/CODE_SIGNING.md.
!ifdef UNINSTALLER_OUT
    !uninstfinalize 'cmd /c copy /y "%1" "${UNINSTALLER_OUT}"' = 0
!endif

; General settings
Name "${DISPLAYNAME}"
OutFile "..\dist\SoccerCamSetup.exe"
InstallDir "$PROGRAMFILES64\${APPNAME}"
InstallDirRegKey HKLM "Software\${APPNAME}" "Install_Dir"
RequestExecutionLevel admin

; Version information for installer properties
VIProductVersion "${VERSION}.${BUILD_NUMBER}"
VIAddVersionKey "ProductName" "${DISPLAYNAME}"
VIAddVersionKey "CompanyName" "${COMPANYNAME}"
VIAddVersionKey "FileDescription" "${DESCRIPTION}"
VIAddVersionKey "FileVersion" "${FULL_VERSION}"
VIAddVersionKey "ProductVersion" "${FULL_VERSION}"
VIAddVersionKey "LegalCopyright" "Copyright (C) 2026 ${COMPANYNAME}"

; Interface Settings
!define MUI_ABORTWARNING
!define MUI_ICON "..\icon.ico"
!define MUI_UNICON "..\icon.ico"
!define MUI_WELCOMEPAGE_TITLE "Welcome to ${DISPLAYNAME} ${FULL_VERSION} Setup"
!define MUI_WELCOMEPAGE_TEXT "This will install ${DISPLAYNAME} ${FULL_VERSION} on your computer: a Windows service that starts with Windows, and a task that starts the tray icon when you sign in.$\r$\n$\r$\nAfter installation, a setup wizard will guide you through configuration.$\r$\n$\r$\nClick Next to continue."

; Pages (simplified - configuration is handled by the onboarding wizard)
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\..\LICENSE"
!include "privacy_page.nsh"
Page custom PrivacyPageShow PrivacyPageLeave
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

; Uninstaller pages
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

; Language
!insertmacro MUI_LANGUAGE "English"

; Detect a prior install and let the user choose upgrade-in-place vs
; clean reinstall. The auto-upgrade flow runs us silently and always
; takes the upgrade path. Interactive runs over an existing install
; (e.g. legacy v0.3.5 user double-clicking SoccerCamSetup.exe to
; manually upgrade) get a prompt:
;   Yes -> upgrade in place: config + storage preserved
;   No  -> uninstall first, wipe ProgramData, then install fresh
;   Cancel -> abort
;
; Either way the install proceeds against the *new* binaries; the only
; difference is whether prior config/storage survives.
Function .onInit
    SetRegView 64
    SetShellVarContext all
    ReadRegStr $0 HKLM "Software\${APPNAME}" "Install_Dir"
    ${If} $0 == ""
        ; No prior install detected.
        Return
    ${EndIf}
    ${If} ${Silent}
        ; Auto-upgrade (service spawned us with /S). Always upgrade in
        ; place; never prompt, never wipe user data.
        Return
    ${EndIf}
    ; NSIS MessageBox supports at most 2 return-check pairs; the third
    ; choice (Cancel) is handled by falling through to Abort.
    MessageBox MB_YESNOCANCEL|MB_ICONQUESTION \
        "An existing ${DISPLAYNAME} install was found at $0.$\r$\n$\r$\nYes: Upgrade in place (preserves config + storage)$\r$\nNo:  Clean reinstall (wipes ${STORAGE_PATH})$\r$\nCancel: Abort" \
        /SD IDYES \
        IDYES _proceed IDNO _cleanFirst
    ; Fallthrough = Cancel.
    Abort
    _cleanFirst:
    ; Run the existing uninstaller silently so the service deregisters
    ; itself and Add/Remove Programs entries clear.
    ${If} ${FileExists} "$0\uninstall.exe"
        ExecWait '"$0\uninstall.exe" /S _?=$0'
    ${EndIf}
    ; Drop per-machine state too -- config.ini, queue state, journal,
    ; the lot. The user explicitly chose "clean reinstall".
    RMDir /r "${STORAGE_PATH}"
    _proceed:
FunctionEnd

; Write the current install phase to disk so a failed/interrupted
; install leaves a breadcrumb. The post-upgrade service reads this
; file on startup and appends it to update_history.jsonl as the
; previous attempt's terminal state. See
; ``video_grouper.update.nsis_marker``.
!macro WritePhase Phase
    Push $0
    CreateDirectory "${STORAGE_PATH}\update"
    FileOpen $0 "${NSIS_PHASE_FILE}" w
    FileWrite $0 "${Phase}"
    FileClose $0
    Pop $0
!macroend

; Block until SoccerCamService actually reaches STOPPED.
;
; `sc.exe stop` is ASYNCHRONOUS -- it returns as soon as the SCM
; accepts the stop control, NOT when the process has exited. The
; previous code slept 1500ms and started overwriting, which raced a
; service that was still shutting down. Windows refuses to overwrite
; a mapped image, so `File /r` failed on the locked exe and on
; _internal\*.pyd -- and because nothing checked the error flag, the
; script wrote "files-copied" .. "complete" regardless. The service
; then restarted on the OLD code, reported the OLD version, saw the
; new release again and reinstalled. Observed 2026-08-03: two full
; 395 MB download+install cycles 35s apart, both reporting 0.5.7,
; ~15 service restarts in 10 minutes.
;
; Timing out here is a HARD FAIL by design: leaving the previous
; version running and retrying on the next check is strictly better
; than overwriting a live install.
!macro WaitForServiceStopped Ticks
    Push $0
    Push $1
    Push $2
    StrCpy $1 0
    ${Do}
        ; Non-zero (typically 1060) means the service isn't registered
        ; at all -- a fresh install has nothing to wait for.
        nsExec::ExecToStack 'sc.exe query SoccerCamService'
        Pop $0
        Pop $2
        ${If} $0 != "0"
            ${ExitDo}
        ${EndIf}
        ; `find` exits 0 only when the STATE line reads STOPPED.
        nsExec::ExecToStack 'cmd.exe /c "sc query SoccerCamService | find $\"STOPPED$\" > nul"'
        Pop $0
        Pop $2
        ${If} $0 == "0"
            ${ExitDo}
        ${EndIf}
        Sleep 500
        IntOp $1 $1 + 1
        ${If} $1 >= ${Ticks}
            !insertmacro WritePhase "service-stop-timeout"
            SetErrorLevel 2
            Abort
        ${EndIf}
    ${Loop}
    Pop $2
    Pop $1
    Pop $0
!macroend

; Same idea for the tray: taskkill /F returns before Windows has
; necessarily torn the process down, and the tray shares
; $INSTDIR\_internal with the service, so a surviving tray locks the
; payload just as effectively.
!macro WaitForProcessGone ExeName Ticks
    Push $0
    Push $1
    Push $2
    StrCpy $1 0
    ${Do}
        nsExec::ExecToStack 'cmd.exe /c "tasklist /FI $\"IMAGENAME eq ${ExeName}$\" | find /I $\"${ExeName}$\" > nul"'
        Pop $0
        Pop $2
        ${If} $0 != "0"
            ${ExitDo}
        ${EndIf}
        Sleep 500
        IntOp $1 $1 + 1
        ${If} $1 >= ${Ticks}
            !insertmacro WritePhase "process-kill-timeout"
            SetErrorLevel 2
            Abort
        ${EndIf}
    ${Loop}
    Pop $2
    Pop $1
    Pop $0
!macroend

Section "Install" SecInstall
    ; Use 64-bit registry view so the 64-bit service can find the keys
    SetRegView 64

    ; Resolve $SMSTARTUP / $DESKTOP / $SMPROGRAMS to the all-users folders
    ; (C:\ProgramData\... and C:\Users\Public\Desktop), not the running
    ; user's profile. Same SHCTX choice makes $APPDATA = C:\ProgramData,
    ; which is the per-machine state path the service falls back to and
    ; where we drop the NSIS phase marker.
    SetShellVarContext all

    !insertmacro WritePhase "started"

    ; Tear down any prior install BEFORE replacing files. The
    ; auto-upgrade flow exits the service cleanly before spawning us,
    ; but the tray is launched via a separate scheduled task and stays
    ; running across the upgrade window. Without an explicit kill,
    ; the new tray.exe lands on disk but the still-running old tray
    ; process holds the singleton lock file -- schtasks /Run below
    ; would fire, the new tray would fail to acquire the lock, and
    ; the user would be left running yesterday's binary against the
    ; new service. Confirmed empirically during Phase 6 v0.3.7 ->
    ; v0.3.8 upgrade testing (LastTaskResult 0x80071420 on the
    ; post-upgrade /Run because of the lock conflict).
    ;
    ; Request the stop, then WAIT for it. Neither command below is
    ; synchronous, so both are followed by an explicit poll (see the
    ; WaitFor* macros above for the reinstall-loop this prevents).
    nsExec::ExecToLog 'sc.exe stop SoccerCamService'
    nsExec::ExecToLog 'taskkill /F /IM SoccerCamTray.exe'

    ; 60 x 500ms = 30s for the service (it has async processors to
    ; unwind), 20 x 500ms = 10s for the force-killed tray.
    !insertmacro WaitForServiceStopped 60
    !insertmacro WaitForProcessGone "SoccerCamTray.exe" 20

    ; Windows can hold the image section a moment past process exit.
    Sleep 500

    ; Copy the merged onedir output (service + tray + shared _internal/).
    ; The multi-target spec at video_grouper/installer/SoccerCam.spec
    ; builds both exes against one dependency tree, so service and tray
    ; live side-by-side under $INSTDIR with a single _internal/ folder.
    SetOutPath "$INSTDIR"
    ; SetOverwrite `on` (the default) reacts to a locked target with a
    ; modal Abort/Retry/Ignore that /S suppresses -- which is how a
    ; skipped payload still reached "complete". `try` sets the error
    ; flag instead, and we hard-fail on it: a partial copy must never
    ; be reported as a successful install.

    ; Builds before the seam math moved into the package bundled the camera
    ; add-on (vpe\stitch_apply.py, runtime\camsh.py ...) under _internal.
    ; The payload no longer has them, and copying over an old install would
    ; leave them behind, so remove them first.
    RMDir /r "$INSTDIR\_internal\vpe"
    Delete "$INSTDIR\_internal\runtime\camsh.py"
    Delete "$INSTDIR\_internal\runtime\__pycache__\camsh.*.pyc"
    RMDir "$INSTDIR\_internal\runtime\__pycache__"
    RMDir "$INSTDIR\_internal\runtime"
    ${If} ${FileExists} "$INSTDIR\_internal\vpe\*.*"
    ${OrIf} ${FileExists} "$INSTDIR\_internal\runtime\camsh.py"
    ${OrIf} ${FileExists} "$INSTDIR\_internal\runtime\__pycache__\camsh.*.pyc"
        !insertmacro WritePhase "legacy-addon-remove-failed"
        SetErrorLevel 2
        Abort
    ${EndIf}

    ; BEGIN retired-ort-providers (tests/test_installer.py runs this block)
    ; Builds before onnxruntime-directml shipped onnxruntime-gpu's CUDA and
    ; TensorRT provider DLLs (313 MB, unusable without CUDA libraries). The
    ; payload no longer has them. Left in place they only take disk space: the
    ; DirectML build never lists or loads them (checked with both DLLs in its
    ; capi folder). So their removal must never stop the upgrade: both are
    ; renamed aside first (all or nothing), and only then deleted. If either
    ; cannot be renamed, both stay as they were, the install goes on, and a note
    ; is left; the next upgrade tries again.
    StrCpy $R8 "$INSTDIR\_internal\onnxruntime\capi\onnxruntime_providers_cuda.dll"
    StrCpy $R9 "$INSTDIR\_internal\onnxruntime\capi\onnxruntime_providers_tensorrt.dll"
    Delete "$R8.retired"
    Delete "$R9.retired"
    ClearErrors
    ${If} ${FileExists} "$R8"
        Rename "$R8" "$R8.retired"
    ${EndIf}
    ${If} ${FileExists} "$R9"
        Rename "$R9" "$R9.retired"
    ${EndIf}
    ${If} ${Errors}
        ; Put back the one that did move. If that fails too, it stays as
        ; .retired (unused either way), and the next upgrade deletes it.
        ClearErrors
        ${If} ${FileExists} "$R8.retired"
            Rename "$R8.retired" "$R8"
        ${EndIf}
        ${If} ${FileExists} "$R9.retired"
            Rename "$R9.retired" "$R9"
        ${EndIf}
        StrCpy $R6 "restored"
        ${If} ${Errors}
            StrCpy $R6 "left"
        ${EndIf}
        CreateDirectory "${STORAGE_PATH}\update"
        FileOpen $R7 "${STORAGE_PATH}\update\retired_ort_providers_kept.txt" w
        ${If} $R6 == "left"
            FileWrite $R7 "The retired CUDA/TensorRT provider DLLs could not all be moved aside or put back: at least one is left as a .retired file. Neither is used; the next upgrade deletes the .retired file and tries again."
        ${Else}
            FileWrite $R7 "The retired CUDA/TensorRT provider DLLs could not be moved aside and were kept (unused; the next upgrade tries again)."
        ${EndIf}
        FileClose $R7
    ${Else}
        Delete "$R8.retired"
        Delete "$R9.retired"
        ; A .retired file still open elsewhere survives Delete: keep the note
        ; saying so until a later upgrade removes it.
        ${If} ${FileExists} "$R8.retired"
        ${OrIf} ${FileExists} "$R9.retired"
            CreateDirectory "${STORAGE_PATH}\update"
            FileOpen $R7 "${STORAGE_PATH}\update\retired_ort_providers_kept.txt" w
            FileWrite $R7 "A retired CUDA/TensorRT provider DLL was moved aside but could not be deleted: it is left as a .retired file. It is not used; the next upgrade deletes it."
            FileClose $R7
        ${Else}
            Delete "${STORAGE_PATH}\update\retired_ort_providers_kept.txt"
        ${EndIf}
    ${EndIf}
    ClearErrors
    ; END retired-ort-providers

    ClearErrors
    SetOverwrite try
    File "..\icon.ico"
    File /r "..\dist\SoccerCam\*"
    SetOverwrite on
    ${If} ${Errors}
        !insertmacro WritePhase "files-copy-failed"
        SetErrorLevel 2
        Abort
    ${EndIf}

    !insertmacro WritePhase "files-copied"

    ; The update-check choice from the privacy page (privacy_page.nsh).
    ; Written BEFORE the service is registered or started: the service
    ; applies it to config.ini as it starts, ahead of its first update
    ; check, so a "no" is honoured from the very first start -- and if the
    ; write fails, the install stops before an auto-start service exists.
    !insertmacro WriteUpdateChoice

    ; Register the Windows service with delayed-auto-start so it
    ; survives reboots without slowing boot. pywin32's
    ; HandleCommandLine "install" verb FAILS when the service already
    ; exists -- so on upgrade-in-place we skip it (the existing
    ; registration already points binPath at this very exe, which
    ; File /r above just replaced). `sc query` returns 0 when the
    ; service is registered, non-zero (typically 1060) when it isn't.
    nsExec::ExecToLog 'sc.exe query SoccerCamService'
    Pop $0
    ${If} $0 != "0"
        ; Fresh install: register the service.
        nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --startup delayed install'
    ${Else}
        ; Upgrade in place: leave registration alone, but force the
        ; start type to delayed-auto-start in case the prior version
        ; was registered with a different setting.
        nsExec::ExecToLog 'sc.exe config SoccerCamService start= delayed-auto'
    ${EndIf}

    ; Always (re-)apply recovery actions. Idempotent and quick, and
    ; it lets us tighten the retry policy in later releases without
    ; needing a clean reinstall.
    nsExec::ExecToLog 'sc.exe failure SoccerCamService reset= 86400 actions= restart/5000/restart/30000/restart/60000'

    !insertmacro WritePhase "service-installed"

    ; Register the tray-launch scheduled task. /RU INTERACTIVE makes
    ; the task run as whoever is currently logged on -- the only
    ; reliable way for a LocalSystem service (or NSIS spawned by it
    ; during auto-upgrade) to land the tray in the active desktop
    ; session. Plain subprocess.Popen("SoccerCamTray.exe") from a
    ; LocalSystem context drops the tray into session 0 where the
    ; user can't see it. See
    ; ``~/.claude/plans/investigate-the-auto-upgrade-process-jiggly-gem.md``
    ; for the precedent (Tailscale, WireGuard, NordVPN, 1Password all
    ; ship this exact pattern).
    ;
    ; /F makes the create idempotent on upgrade; /SC ONLOGON gives
    ; us a logon trigger so the tray comes back automatically after
    ; reboot; /RL LIMITED runs unelevated since the tray doesn't
    ; need admin. We can additionally drive an on-demand launch via
    ; ``schtasks /Run /TN SoccerCamTrayLaunch`` from anywhere
    ; (installer below, service-side helper post-upgrade).
    ; schtasks /Create /TR "<path with spaces>" silently mangles the
    ; action -- the OS task store ends up with Execute="C:\Program"
    ; and Arguments="Files\...\SoccerCamTray.exe", so the logon
    ; trigger fires but Windows fails the spawn with 0x80070002
    ; (file not found). Confirmed empirically on Win11 in Phase 6
    ; verification. PowerShell's Register-ScheduledTask has a real
    ; Execute/Arguments split, so we go through it instead.
    FileOpen $0 "$TEMP\vg-register-tray-task.ps1" w
    FileWrite $0 "$$action = New-ScheduledTaskAction -Execute '$INSTDIR\SoccerCamTray.exe'$\r$\n"
    FileWrite $0 "$$trigger = New-ScheduledTaskTrigger -AtLogOn$\r$\n"
    FileWrite $0 "$$principal = New-ScheduledTaskPrincipal -GroupId 'INTERACTIVE' -RunLevel Limited$\r$\n"
    FileWrite $0 "Register-ScheduledTask -TaskName '${TRAY_TASK_NAME}' -Action $$action -Trigger $$trigger -Principal $$principal -Force | Out-Null$\r$\n"
    FileClose $0
    nsExec::ExecToLog 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$TEMP\vg-register-tray-task.ps1"'
    Delete "$TEMP\vg-register-tray-task.ps1"

    ; Desktop shortcut so the user can manually launch the tray /
    ; open the dashboard. We DON'T create $SMSTARTUP -- the
    ; scheduled task's logon trigger replaces it (avoiding a
    ; double-launch race).
    CreateShortCut "$DESKTOP\Soccer-Cam.lnk" "$INSTDIR\SoccerCamTray.exe" "" "$INSTDIR\icon.ico"

    !insertmacro WritePhase "scheduled-task-registered"

    ; Start the service so the FastAPI wizard at :8765 is reachable
    ; before the tray opens the browser. Skip in silent mode so /S
    ; CI runs stay headless. (Silent installs also happen during
    ; auto-upgrade: the service spawns us with /S and exits; we
    ; come up cleanly when the service's StartService below fires.)
    ; Both branches do the same thing -- WaitForServiceStopped above
    ; guarantees the old service is gone and the payload landed, so
    ; there is nothing left to distinguish. (The prior comment here
    ; claimed the auto-upgrade path had "exited cleanly before we got
    ; here"; it hadn't, which is what the wait now enforces.)
    nsExec::ExecToLog 'sc.exe start SoccerCamService'

    !insertmacro WritePhase "service-started"

    ; Launch tray in the interactive session. Going through the
    ; scheduled task (rather than NSIS's Exec) is what makes this
    ; work both at first-install (NSIS run by a user) AND at
    ; auto-upgrade (NSIS run by the LocalSystem service, where a
    ; direct Exec would land in session 0).
    ${IfNot} ${Silent}
        nsExec::ExecToLog 'schtasks /Run /TN "${TRAY_TASK_NAME}"'
    ${Else}
        ; Auto-upgrade silent path: bring the tray back too.
        nsExec::ExecToLog 'schtasks /Run /TN "${TRAY_TASK_NAME}"'
    ${EndIf}

    !insertmacro WritePhase "tray-launched"

    ; Create uninstaller
!ifdef SIGNED_UNINSTALLER
    File "/oname=$INSTDIR\uninstall.exe" "${SIGNED_UNINSTALLER}"
!else
    WriteUninstaller "$INSTDIR\uninstall.exe"
!endif

    ; Add uninstall information to Add/Remove Programs
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "DisplayName" "${DISPLAYNAME}"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "UninstallString" "$\"$INSTDIR\uninstall.exe$\""
    ; The silent counterpart. winget, Chocolatey and MDM tooling look for
    ; QuietUninstallString; with only UninstallString they fall back to
    ; launching the interactive uninstaller, which never completes unattended.
    ; _?= keeps NSIS from copying itself to %TEMP% and detaching, so the
    ; caller's process actually waits for the uninstall to finish.
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "QuietUninstallString" "$\"$INSTDIR\uninstall.exe$\" /S _?=$INSTDIR"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "DisplayIcon" "$INSTDIR\icon.ico"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "DisplayVersion" "${FULL_VERSION}"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "Publisher" "${COMPANYNAME}"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "InstallLocation" "$INSTDIR"

    ; Pin the per-machine StoragePath the service looks up at boot
    ; (video_grouper/service/main.py reads this before falling back
    ; to %ProgramData%\SoccerCam). The wizard can rewrite this
    ; later if the user picks a different storage path.
    WriteRegStr HKLM "Software\${APPNAME}" "StoragePath" "${STORAGE_PATH}"

    ; Record where we installed, because InstallDirRegKey (top of this file)
    ; reads it back to default $INSTDIR on the next run. Without it an
    ; upgrade over a custom location silently retargets to $PROGRAMFILES64
    ; and leaves the old directory behind -- and the auto-updater runs the
    ; installer with no /D, so it is the upgrade path that hits this.
    WriteRegStr HKLM "Software\${APPNAME}" "Install_Dir" "$INSTDIR"
    !insertmacro WritePhase "complete"
SectionEnd

Section "Uninstall"
    SetRegView 64
    ; Match the install side: target the all-users shortcut folders,
    ; not the per-user profile of whoever is running the uninstaller.
    SetShellVarContext all
    ; Stop and remove the service silently
    nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" stop'
    nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" remove'

    ; Kill tray if running
    nsExec::ExecToLog 'taskkill /F /IM SoccerCamTray.exe'

    ; Drop the scheduled task. /F suppresses the "are you sure"
    ; prompt; missing-task error is harmless on a partial install
    ; that never got this far.
    nsExec::ExecToLog 'schtasks /Delete /F /TN "${TRAY_TASK_NAME}"'

    ; Remove the tray lock file from the storage path so a leftover
    ; lock from a forced-kill doesn't block the next install's tray.
    ; StoragePath is set by the installer in HKLM\Software\SoccerCam.
    ReadRegStr $0 HKLM "Software\${APPNAME}" "StoragePath"
    ${If} $0 != ""
        Delete "$0\tray_agent.lock"
    ${EndIf}

    ; Drop the NSIS phase marker (best-effort, may not exist).
    Delete "${NSIS_PHASE_FILE}"
    RMDir "${STORAGE_PATH}\update"

    ; Recursively remove everything we shipped: the merged spec drops
    ; both exes + a shared _internal/ directly under $INSTDIR.
    RMDir /r "$INSTDIR\_internal"
    Delete "$INSTDIR\SoccerCamService.exe"
    Delete "$INSTDIR\SoccerCamTray.exe"
    Delete "$INSTDIR\icon.ico"
    Delete "$INSTDIR\uninstall.exe"

    ; Remove shortcuts (legacy $SMSTARTUP entry from pre-Phase-4
    ; installs, plus the desktop one we still create).
    Delete "$SMSTARTUP\Soccer-Cam Tray.lnk"
    Delete "$DESKTOP\Soccer-Cam.lnk"

    ; Remove install directory
    RMDir "$INSTDIR"

    ; Remove registry keys
    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}"
    DeleteRegKey HKLM "Software\${APPNAME}"
SectionEnd
