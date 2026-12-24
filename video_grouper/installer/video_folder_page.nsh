; Installer page: where the videos go.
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

    ${NSD_CreateLabel} 0 0 100% 20u "${DISPLAYNAME} saves your games in this folder. In a folder that holds other things, or on a whole drive, it makes a folder of its own."
    Pop $0
    ${NSD_CreateDirRequest} 0 26u 76% 13u "$VideoFolder"
    Pop $VideoFolderText
    ${NSD_OnChange} $VideoFolderText VideoFolderChanged
    ${NSD_CreateBrowseButton} 79% 26u 21% 13u "Browse..."
    Pop $0
    ${NSD_OnClick} $0 VideoFolderBrowse
    ${NSD_CreateLabel} 0 46u 100% 20u ""
    Pop $VideoSpace
    ${NSD_CreateLabel} 0 72u 100% 30u "If you choose a USB drive, keep it plugged in. You can change the folder later: click the ${DISPLAYNAME} icon by the clock and choose Video folder..."
    Pop $0
    Call VideoFolderSpace

    nsDialogs::Show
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

Function VideoFolderPageLeave
    ${NSD_GetText} $VideoFolderText $VideoFolder
    StrCpy $0 $VideoFolder 1 1
    StrCpy $1 $VideoFolder 1 2
    ${If} $0 != ":"
    ${OrIf} $1 != "\"
        MessageBox MB_ICONEXCLAMATION|MB_OK "Choose a folder on a drive in or plugged into this computer."
        Abort
    ${EndIf}
    StrCpy $0 $VideoFolder 3
    ClearErrors
    ${DriveSpace} "$0" "/D=T /S=M" $1
    ${If} ${Errors}
        MessageBox MB_ICONEXCLAMATION|MB_OK "The drive $0 is not there. Plug it in, or choose another folder."
        Abort
    ${EndIf}
FunctionEnd

; Called from the Install section once the programs are in place. A folder that
; can't be used does not stop the install: videos go to the default one.
!macro AllowVideoFolder
    ${If} $VideoFolder != ""
        ; "\." because a "\" before the closing quote would escape it.
        nsExec::ExecToLog '"$INSTDIR\SoccerCamService.exe" --allow-folder-inside videos "$VideoFolder\."'
        Pop $0
        ${If} $0 != "0"
            MessageBox MB_ICONEXCLAMATION|MB_OK "${DISPLAYNAME} can't save videos in $VideoFolder. For now they go to ${VIDEO_FOLDER_DEFAULT}. To choose another folder, click the ${DISPLAYNAME} icon by the clock after the installation and choose Video folder..." /SD IDOK
        ${EndIf}
    ${EndIf}
!macroend
