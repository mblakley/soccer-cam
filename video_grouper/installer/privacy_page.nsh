; Installer page: what gets installed, and the update-check choice.
;
; The update check is an explicit choice with nothing preselected: Next stays
; disabled until one option is picked. The choice is written to
; AutoUpdateChoice ("true" / "false") in ${STATE_KEY} by the Install section;
; the service copies it into [APP] auto_update in config.ini at its next start and deletes the value (video_grouper/update/install_choice.py).
; "false" turns off the check itself, not only automatic installation.
;
; Silent runs (the auto-upgrade) never show pages, so an upgrade keeps the
; setting already in config.ini.

!include "nsDialogs.nsh"

Var PrivacyDialog
Var UpdateYes
Var UpdateNo
Var UpdateChoice

Function PrivacyPageShow
    !insertmacro MUI_HEADER_TEXT "What gets installed, and updates" \
        "Read this, then choose whether ${DISPLAYNAME} may check for updates."
    nsDialogs::Create 1018
    Pop $PrivacyDialog
    ${If} $PrivacyDialog == error
        Abort
    ${EndIf}

    ${NSD_CreateLabel} 0 0 100% 52u "${DISPLAYNAME} installs two things that run without you starting them:$\r$\n$\r$\n  -  a Windows service, SoccerCamService, which starts with Windows and runs in the background, even when nobody is signed in; and$\r$\n  -  a logon task, ${TRAY_TASK_NAME}, which starts the tray icon each time someone signs in.$\r$\n$\r$\nUninstalling removes them."
    Pop $0

    ${NSD_CreateLabel} 0 56u 100% 30u "Updates: ${DISPLAYNAME} can ask GitHub for a newer release at startup and every hour, then download and install it once no work is running, using a second service, ${UPDATER_NAME}, that runs only for that. Each check sends GitHub your IP address and ordinary request headers, with no account or identifier."
    Pop $0

    ${NSD_CreateRadioButton} 8u 88u 95% 12u "Check for updates and install them automatically"
    Pop $UpdateYes
    ${NSD_OnClick} $UpdateYes PrivacyChoiceMade

    ${NSD_CreateRadioButton} 8u 102u 95% 12u "Don't check for updates"
    Pop $UpdateNo
    ${NSD_OnClick} $UpdateNo PrivacyChoiceMade

    ${NSD_CreateLabel} 0 120u 100% 22u "You can change this later in the dashboard's settings. Privacy policy: https://github.com/mblakley/soccer-cam/blob/main/PRIVACY.md"
    Pop $0

    ; Coming back with Back keeps the earlier answer.
    ${If} $UpdateChoice == "true"
        ${NSD_Check} $UpdateYes
    ${ElseIf} $UpdateChoice == "false"
        ${NSD_Check} $UpdateNo
    ${EndIf}
    Call PrivacyUpdateNextButton

    nsDialogs::Show
FunctionEnd

Function PrivacyChoiceMade
    Pop $0
    ${NSD_GetState} $UpdateYes $1
    ${If} $1 == ${BST_CHECKED}
        StrCpy $UpdateChoice "true"
    ${Else}
        StrCpy $UpdateChoice "false"
    ${EndIf}
    Call PrivacyUpdateNextButton
FunctionEnd

Function PrivacyUpdateNextButton
    GetDlgItem $0 $HWNDPARENT 1
    ${If} $UpdateChoice == ""
        EnableWindow $0 0
    ${Else}
        EnableWindow $0 1
    ${EndIf}
FunctionEnd

Function PrivacyPageLeave
    ${If} $UpdateChoice == ""
        MessageBox MB_ICONEXCLAMATION|MB_OK "Choose whether ${DISPLAYNAME} may check for updates."
        Abort
    ${EndIf}
FunctionEnd

; Called from the Install section (64-bit registry view already set).
; A choice that cannot be recorded stops the install before the service
; starts, so a "no" is never lost to the default.
!macro WriteUpdateChoice
    ${If} $UpdateChoice != ""
        ClearErrors
        WriteRegStr HKLM "${STATE_KEY}" "AutoUpdateChoice" "$UpdateChoice"
        ${If} ${Errors}
            !insertmacro WritePhase "update-choice-write-failed"
            MessageBox MB_ICONSTOP|MB_OK "Could not record the update choice in the registry." /SD IDOK
            SetErrorLevel 2
            Abort
        ${EndIf}
    ${EndIf}
!macroend
