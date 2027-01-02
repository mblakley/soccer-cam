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
; What people see: the version the app reports (video_grouper/version.py).
!if "${BUILD_NUMBER}" == "0"
    !define APP_VERSION "${VERSION}"
!else
    !define APP_VERSION "${VERSION}-dev.${BUILD_NUMBER}"
!endif
; What Windows needs in a file's properties: four numbers.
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
; HKLM\Software\SoccerCam\StoragePath is unset.
;
; The service, which has a limited account, can write this folder. This script
; has administrator rights, also when the updater runs it with nobody watching,
; so it must not create, write or delete files in there: a link the service put
; in place of one would send that to any file on the computer. What has to
; change there goes through SoccerCamService.exe, which checks for that.
!define STORAGE_PATH "$APPDATA\${APPNAME}"
; Notes for the service, in the one key it may write (utils/service_state.py).
!define STATE_KEY "Software\${APPNAME}\ServiceState"

; The service runs under an account Windows makes for it alone, with the rights
; of an ordinary user. SERVICE_SID is that account ("sc showsid SoccerCamService":
; it follows from the name). utils/service_access.py names both too.
!define SERVICE_ACCOUNT "NT SERVICE\SoccerCamService"
!define SERVICE_SID "S-1-5-80-481381018-2484195316-2484281963-1208054232-3188436020"
; Updates are installed by a second service, with full rights, that runs only
; when it is started (update/updater.py).
!define UPDATER_NAME "SoccerCamUpdater"
!define UPDATER_SETTINGS 'binPath= "\"$INSTDIR\SoccerCamService.exe\" --updater" start= demand obj= LocalSystem DisplayName= "Soccer-Cam Updater"'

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
; Always here, on upgrades too (see the start of the Install section).
InstallDir "$PROGRAMFILES64\${APPNAME}"
RequestExecutionLevel admin

; Version information for installer properties
VIProductVersion "${VERSION}.${BUILD_NUMBER}"
VIAddVersionKey "ProductName" "${DISPLAYNAME}"
VIAddVersionKey "CompanyName" "${COMPANYNAME}"
VIAddVersionKey "FileDescription" "${DESCRIPTION}"
VIAddVersionKey "FileVersion" "${FULL_VERSION}"
VIAddVersionKey "ProductVersion" "${APP_VERSION}"
VIAddVersionKey "LegalCopyright" "Copyright (C) 2026 ${COMPANYNAME}"

; Interface Settings
!define MUI_ABORTWARNING
!define MUI_ICON "..\icon.ico"
!define MUI_UNICON "..\icon.ico"
!define MUI_WELCOMEPAGE_TITLE "Welcome to ${DISPLAYNAME} ${APP_VERSION} Setup"
!define MUI_WELCOMEPAGE_TEXT "This will install ${DISPLAYNAME} ${APP_VERSION} on your computer: a Windows service that starts with Windows, and a task that starts the tray icon when you sign in.$\r$\n$\r$\nAfter installation, a setup wizard will guide you through configuration.$\r$\n$\r$\nClick Next to continue."

; Pages (simplified - configuration is handled by the onboarding wizard)
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\..\LICENSE"
!include "privacy_page.nsh"
Page custom PrivacyPageShow PrivacyPageLeave
!include "video_folder_page.nsh"
Page custom VideoFolderPageShow VideoFolderPageLeave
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
        ; Auto-upgrade (the updater spawned us with /S). Always upgrade in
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
    ; the lot. The user explicitly chose "clean reinstall". Not RMDir /r, which
    ; goes into a link and deletes what is there; rd deletes the link.
    nsExec::ExecToLog 'cmd.exe /c rd /s /q "${STORAGE_PATH}"'
    _proceed:
FunctionEnd

; Note the current install phase so a failed/interrupted
; install leaves a breadcrumb. The post-upgrade service reads it
; on startup and appends it to update_history.jsonl as the
; previous attempt's terminal state. See
; ``video_grouper.update.nsis_marker``.
!macro WritePhase Phase
    WriteRegStr HKLM "${STATE_KEY}" "InstallPhase" "${Phase}"
!macroend

; Run a command that has to work. If it does not, note the phase, start the
; service again as it is now, and stop.
!macro RunOrFail Phase Command
    nsExec::ExecToLog '${Command}'
    Pop $0
    ${If} $0 != "0"
        !insertmacro WritePhase "${Phase}"
        nsExec::ExecToLog 'sc.exe start SoccerCamService'
        SetErrorLevel 2
        Abort
    ${EndIf}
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

    ; The updater runs programs from $INSTDIR with full rights, so nobody but an
    ; administrator may be able to change them. That is so under Program Files
    ; and seldom elsewhere: on other drives every user may write by default. An
    ; install in another folder moves here; its old folder is left as it is.
    StrCpy $INSTDIR "$PROGRAMFILES64\${APPNAME}"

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
    ; The service runs video processing in a second SoccerCamService.exe,
    ; which ends with it. Make sure neither still holds the files.
    nsExec::ExecToLog 'taskkill /F /IM SoccerCamService.exe'
    !insertmacro WaitForProcessGone "SoccerCamService.exe" 20

    ; Windows can hold the image section a moment past process exit.
    Sleep 500

    ; Register the updater, before anything is replaced: whatever interrupts
    ; this run, the version it leaves behind can still update itself.
    ; "create" fails when it is there already; "config" then brings it up to date.
    nsExec::ExecToLog 'sc.exe create ${UPDATER_NAME} ${UPDATER_SETTINGS}'
    !insertmacro RunOrFail "updater-register-failed" 'sc.exe config ${UPDATER_NAME} ${UPDATER_SETTINGS}'
    nsExec::ExecToLog 'sc.exe description ${UPDATER_NAME} "Installs Soccer-Cam updates. Runs only when there is one."'
    ; What Windows gives a new service, plus start (RP) for the Soccer-Cam
    ; service's account. Nobody else gains anything.
    !insertmacro RunOrFail "updater-register-failed" 'sc.exe sdset ${UPDATER_NAME} "D:(A;;CCLCSWRPWPDTLOCRRC;;;SY)(A;;CCDCLCSWRPWPDTLOCRSDRCWDWO;;;BA)(A;;CCLCSWLOCRRC;;;IU)(A;;CCLCSWLOCRRC;;;SU)(A;;RP;;;${SERVICE_SID})"'
    !insertmacro WritePhase "updater-registered"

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

    ; Let the service's account use Soccer-Cam's folders, before it gets it.
    ; Not 0: it could not reach its files under that account.
    nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --allow-service-account'
    Pop $1

    ; The folder chosen for videos, before anything is saved in it.
    !insertmacro AllowVideoFolder

    ; Register the Windows service with delayed-auto-start so it
    ; survives reboots without slowing boot. pywin32's
    ; HandleCommandLine "install" verb FAILS when the service already
    ; exists -- so on upgrade-in-place we skip it. `sc query` returns 0
    ; when the service is registered, non-zero (typically 1060) when it isn't.
    nsExec::ExecToLog 'sc.exe query SoccerCamService'
    Pop $0
    ${If} $0 != "0"
        ${If} $1 != "0"
            !insertmacro WritePhase "data-access-failed"
            MessageBox MB_ICONSTOP|MB_OK "Could not let the ${DISPLAYNAME} service use ${STORAGE_PATH}." /SD IDOK
            SetErrorLevel 2
            Abort
        ${EndIf}
        ; Fresh install: register the service, under its own account at once.
        nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --username "${SERVICE_ACCOUNT}" --startup delayed install'
    ${EndIf}
    ; An upgrade: the program may have moved, and the prior version
    ; may have been registered with a different start type.
    !insertmacro RunOrFail "service-account-failed" 'sc.exe config SoccerCamService binPath= "\"$INSTDIR\SoccerCamService.exe\"" start= delayed-auto'
    ${If} $1 == "0"
        ; Every service may act as whoever connects to it (SeImpersonate), a
        ; common way from a service to full control of the computer. This one
        ; needs no such right, so it keeps only the one every user has.
        !insertmacro RunOrFail "service-account-failed" 'sc.exe privs SoccerCamService SeChangeNotifyPrivilege'
        !insertmacro RunOrFail "service-account-failed" 'sc.exe config SoccerCamService obj= "${SERVICE_ACCOUNT}"'
    ${Else}
        ; An upgrade from a version whose service ran as SYSTEM, with a video
        ; folder that is not there now, for example. Recording goes on as before;
        ; the service logs why, and the next installer run tries again.
        DetailPrint "The service keeps its account: it could not be given access to its folders."
    ${EndIf}

    ; Always (re-)apply recovery actions. Idempotent and quick, and
    ; it lets us tighten the retry policy in later releases without
    ; needing a clean reinstall.
    nsExec::ExecToLog 'sc.exe failure SoccerCamService reset= 86400 actions= restart/5000/restart/30000/restart/60000'

    ; Let signed-in users restart this one service from the tray. This is the
    ; list Windows gives a new service, with start (RP) and stop (WP) added for
    ; interactive users (IU); they could already read its status. SYSTEM (SY),
    ; administrators (BA) and services (SU) keep what they had, and nobody
    ; gains the right to change the service (DC) or this list (WD, WO). The
    ; service's own account may start it: it does after a settings change.
    nsExec::ExecToLog 'sc.exe sdset SoccerCamService "D:(A;;CCLCSWRPWPDTLOCRRC;;;SY)(A;;CCDCLCSWRPWPDTLOCRSDRCWDWO;;;BA)(A;;CCLCSWRPWPLOCRRC;;;IU)(A;;CCLCSWLOCRRC;;;SU)(A;;RP;;;${SERVICE_SID})"'

    ; Record who is installing, and limit config.ini and the sign-in files an
    ; earlier version left to them, SYSTEM and administrators. The service
    ; keeps the files it writes that way (utils/private_files.py).
    nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --protect-files'

    !insertmacro WritePhase "service-installed"

    ; Register the tray-launch scheduled task. /RU INTERACTIVE makes
    ; the task run as whoever is currently logged on -- the only
    ; reliable way for a LocalSystem service (as NSIS is spawned by one
    ; during auto-upgrade) to land the tray in the active desktop
    ; session. Plain subprocess.Popen("SoccerCamTray.exe") from a
    ; LocalSystem context drops the tray into session 0 where the
    ; user can't see it. Tailscale, WireGuard, NordVPN and 1Password
    ; all ship this exact pattern.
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
    ; $PLUGINSDIR is this run's own folder. $TEMP, for SYSTEM, is one where any
    ; user could put the script first and change it before it runs.
    InitPluginsDir
    FileOpen $0 "$PLUGINSDIR\register-tray-task.ps1" w
    FileWrite $0 "$$action = New-ScheduledTaskAction -Execute '$INSTDIR\SoccerCamTray.exe'$\r$\n"
    FileWrite $0 "$$trigger = New-ScheduledTaskTrigger -AtLogOn$\r$\n"
    FileWrite $0 "$$principal = New-ScheduledTaskPrincipal -GroupId 'INTERACTIVE' -RunLevel Limited$\r$\n"
    FileWrite $0 "Register-ScheduledTask -TaskName '${TRAY_TASK_NAME}' -Action $$action -Trigger $$trigger -Principal $$principal -Force | Out-Null$\r$\n"
    FileClose $0
    nsExec::ExecToLog 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PLUGINSDIR\register-tray-task.ps1"'
    Delete "$PLUGINSDIR\register-tray-task.ps1"

    ; Desktop and Start menu shortcuts so the user can manually launch the tray /
    ; open the dashboard. We DON'T create $SMSTARTUP -- the
    ; scheduled task's logon trigger replaces it (avoiding a
    ; double-launch race).
    CreateShortCut "$DESKTOP\Soccer-Cam.lnk" "$INSTDIR\SoccerCamTray.exe" "" "$INSTDIR\icon.ico"
    CreateShortCut "$SMPROGRAMS\Soccer-Cam.lnk" "$INSTDIR\SoccerCamTray.exe" "" "$INSTDIR\icon.ico"

    !insertmacro WritePhase "scheduled-task-registered"

    ; Start the service so the FastAPI wizard at :8765 is reachable
    ; before the tray opens the browser. Skip in silent mode so /S
    ; CI runs stay headless. (Silent installs also happen during
    ; auto-upgrade: the updater spawns us with /S and exits; we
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
    ; auto-upgrade (NSIS run by the updater service, where a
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
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "DisplayVersion" "${APP_VERSION}"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "Publisher" "${COMPANYNAME}"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}" "InstallLocation" "$INSTDIR"

    ; Pin the per-machine StoragePath the service looks up at boot
    ; (video_grouper/service/main.py reads this before falling back
    ; to %ProgramData%\SoccerCam). The wizard can rewrite this
    ; later if the user picks a different storage path.
    WriteRegStr HKLM "Software\${APPNAME}" "StoragePath" "${STORAGE_PATH}"

    ; Record where we installed: .onInit looks here for an existing install.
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

    ; The updater, and whatever else still runs from this folder.
    nsExec::ExecToLog 'taskkill /F /IM SoccerCamService.exe'
    ; Both waits: Windows keeps the files a program has loaded until it has
    ; really ended, so RMDir would leave them behind.
    !insertmacro WaitForProcessGone "SoccerCamService.exe" 60
    nsExec::ExecToLog 'sc.exe delete ${UPDATER_NAME}'

    ; The profile folder Windows made for the service's account.
    nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --forget-service-account'

    ; Kill tray if running
    nsExec::ExecToLog 'taskkill /F /IM SoccerCamTray.exe'
    !insertmacro WaitForProcessGone "SoccerCamTray.exe" 60

    ; Drop the scheduled task. /F suppresses the "are you sure"
    ; prompt; missing-task error is harmless on a partial install
    ; that never got this far.
    nsExec::ExecToLog 'schtasks /Delete /F /TN "${TRAY_TASK_NAME}"'

    ; Recursively remove everything we shipped: the merged spec drops
    ; both exes + a shared _internal/ directly under $INSTDIR.
    RMDir /r "$INSTDIR\_internal"
    ; The updater's downloads and log.
    RMDir /r "$INSTDIR\update"
    Delete "$INSTDIR\SoccerCamService.exe"
    Delete "$INSTDIR\SoccerCamTray.exe"
    Delete "$INSTDIR\icon.ico"
    Delete "$INSTDIR\uninstall.exe"

    ; Remove shortcuts (legacy $SMSTARTUP entry from pre-Phase-4
    ; installs, plus the ones we still create).
    Delete "$SMSTARTUP\Soccer-Cam Tray.lnk"
    Delete "$DESKTOP\Soccer-Cam.lnk"
    Delete "$SMPROGRAMS\Soccer-Cam.lnk"

    ; Remove install directory
    RMDir "$INSTDIR"

    ; Remove registry keys
    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APPNAME}"
    DeleteRegKey HKLM "Software\${APPNAME}"
SectionEnd
