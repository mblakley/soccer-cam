; Installer page: where new games are saved, and where finished ones go.
;
; Only for a new install. An existing one keeps the folder it uses (the page is
; skipped), and so does a silent run, which shows no pages: a new silent install
; uses the default folder.
;
; The page only asks. SoccerCamService.exe --allow-folder-inside makes the folder,
; gives the service access and records it (utils/video_folder.py), once the program
; is in place and before the service starts.

Var VideoDialog
Var VideoFolder
Var VideoFolderText
Var VideoSpace
Var FinishedCheck
Var FinishedMoves
Var FinishedFolder
Var FinishedText
Var FinishedBrowse
Var FinishedNote

!define VIDEO_FOLDER_DEFAULT "${STORAGE_PATH}\storage"

Function VideoFolderPageShow
    SetRegView 64
    SetShellVarContext all
    ReadRegStr $0 HKLM "Software\${APPNAME}" "Install_Dir"
    ${If} $0 != ""
    ${OrIf} ${FileExists} "${STORAGE_PATH}\config.ini"
        StrCpy $VideoFolder ""
        Abort
    ${EndIf}
    ${If} $VideoFolder == ""
        StrCpy $VideoFolder "${VIDEO_FOLDER_DEFAULT}"
    ${EndIf}

    !insertmacro MUI_HEADER_TEXT "Where should your videos go?" \
        "Games take a lot of room. A second drive or a USB drive works too."
    nsDialogs::Create 1018
    Pop $VideoDialog
    ${If} $VideoDialog == error
        Abort
    ${EndIf}

    ${NSD_CreateLabel} 0 0 100% 20u "${DISPLAYNAME} saves your games here. If you pick a whole drive or a folder with other files, ${DISPLAYNAME} makes its own folder inside."
    Pop $0
    ${NSD_CreateDirRequest} 0 26u 76% 13u "$VideoFolder"
    Pop $VideoFolderText
    ${NSD_OnChange} $VideoFolderText VideoFolderChanged
    ${NSD_CreateBrowseButton} 79% 26u 21% 13u "Browse..."
    Pop $0
    ${NSD_OnClick} $0 VideoFolderBrowse
    ${NSD_CreateLabel} 0 42u 100% 10u ""
    Pop $VideoSpace

    ${NSD_CreateCheckbox} 0 58u 100% 12u "Move finished games to another folder"
    Pop $FinishedCheck
    ${NSD_SetState} $FinishedCheck $FinishedMoves
    ${NSD_OnClick} $FinishedCheck FinishedChanged
    ${NSD_CreateDirRequest} 0 74u 76% 13u "$FinishedFolder"
    Pop $FinishedText
    ${NSD_CreateBrowseButton} 79% 74u 21% 13u "Browse..."
    Pop $FinishedBrowse
    ${NSD_OnClick} $FinishedBrowse FinishedFolderBrowse
    ${NSD_CreateLabel} 0 90u 100% 10u "After a game finishes uploading, ${DISPLAYNAME} moves its videos to this folder."
    Pop $FinishedNote

    ${NSD_CreateLabel} 0 114u 100% 24u "If you choose a USB drive, keep it plugged in. To change folders later, click the ${DISPLAYNAME} icon by the clock and choose Change video folder."
    Pop $0
    Call FinishedShow
    Call VideoFolderSpace

    nsDialogs::Show
FunctionEnd

Function FinishedChanged
    Pop $0
    Call FinishedShow
FunctionEnd

; The second folder is there only when finished games are moved.
Function FinishedShow
    ${NSD_GetState} $FinishedCheck $FinishedMoves
    StrCpy $0 ${SW_HIDE}
    ${If} $FinishedMoves == ${BST_CHECKED}
        StrCpy $0 ${SW_SHOW}
    ${EndIf}
    ShowWindow $FinishedText $0
    ShowWindow $FinishedBrowse $0
    ShowWindow $FinishedNote $0
FunctionEnd

Function FinishedFolderBrowse
    Pop $0
    nsDialogs::SelectFolderDialog "Where should finished games go?" "$FinishedFolder"
    Pop $0
    ${If} $0 != error
        ${NSD_SetText} $FinishedText "$0"
    ${EndIf}
FunctionEnd

Function VideoFolderBrowse
    Pop $0
    nsDialogs::SelectFolderDialog "Where should your videos go?" "$VideoFolder"
    Pop $0
    ${If} $0 != error
        ${NSD_SetText} $VideoFolderText "$0"
    ${EndIf}
FunctionEnd

Function VideoFolderChanged
    Pop $0
    ${NSD_GetText} $VideoFolderText $VideoFolder
    Call VideoFolderSpace
FunctionEnd

; One line when there is little room. The numbers are those of utils/video_folder.py.
Function VideoFolderSpace
    StrCpy $1 $VideoFolder 3
    StrCpy $2 ""
    ClearErrors
    ${DriveSpace} "$1" "/D=F /S=G" $0
    ${IfNot} ${Errors}
    ${AndIf} $0 < 100
        StrCpy $3 $VideoFolder 2
        StrCpy $2 "A game takes roughly 30 GB; $3 has $0 GB free."
    ${EndIf}
    ${NSD_SetText} $VideoSpace "$2"
FunctionEnd

; Stops at the page when a folder can't be right.
!macro CheckFolder FOLDER
    StrCpy $0 ${FOLDER} 1 1
    StrCpy $1 ${FOLDER} 1 2
    ${If} $0 != ":"
    ${OrIf} $1 != "\"
        MessageBox MB_ICONEXCLAMATION|MB_OK "Choose a folder on a drive inside or plugged into this computer."
        Abort
    ${EndIf}
    StrCpy $0 ${FOLDER} 3
    ClearErrors
    ${DriveSpace} "$0" "/D=T /S=M" $1
    ${If} ${Errors}
        MessageBox MB_ICONEXCLAMATION|MB_OK "Drive $0 isn't connected. Plug it in, or choose another folder."
        Abort
    ${EndIf}
!macroend

Function VideoFolderPageLeave
    ${NSD_GetText} $VideoFolderText $VideoFolder
    ${NSD_GetText} $FinishedText $FinishedFolder
    ${NSD_GetState} $FinishedCheck $FinishedMoves
    !insertmacro CheckFolder $VideoFolder
    ${If} $FinishedMoves == ${BST_CHECKED}
        !insertmacro CheckFolder $FinishedFolder
    ${EndIf}
FunctionEnd

; Called from the Install section once the programs are in place. A folder that
; can't be used does not stop the install: videos go to the default one, and
; finished games stay where they are.
!macro AllowVideoFolder
    ; So that a folder in Videos can be chosen later too. An update runs as SYSTEM,
    ; whose "Videos" the command refuses.
    SetShellVarContext current
    StrCpy $0 $VIDEOS
    SetShellVarContext all
    nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --allow-new-folders "$0\."'
    Pop $0
    ${If} $VideoFolder != ""
        ; "\." because a "\" before the closing quote would escape it.
        nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --allow-folder-inside videos "$VideoFolder\."'
        Pop $0
        ${If} $0 != "0"
            MessageBox MB_ICONEXCLAMATION|MB_OK "${DISPLAYNAME} can't save videos in $VideoFolder, so they'll go to ${VIDEO_FOLDER_DEFAULT} for now. To pick another folder after installing, click the ${DISPLAYNAME} icon by the clock and choose Change video folder." /SD IDOK
        ${EndIf}
        ${If} $FinishedMoves == ${BST_CHECKED}
            nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --allow-folder-inside archive "$FinishedFolder\."'
            Pop $0
            ${If} $0 != "0"
                MessageBox MB_ICONEXCLAMATION|MB_OK "${DISPLAYNAME} can't save videos in $FinishedFolder, so finished games will stay where they are for now. To pick another folder after installing, click the ${DISPLAYNAME} icon by the clock and choose Change video folder." /SD IDOK
            ${EndIf}
        ${EndIf}
    ${EndIf}
!macroend
