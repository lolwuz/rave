; RAVE installer (Inno Setup 6). Build with installer/build.ps1, which passes AppVersion.
; Per-user install, no admin: RAVE lives in %LOCALAPPDATA%\Programs\RAVE, where it can
; also download its AI models. Optional: download and install OpenRGB (asks for admin).

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define OpenRGBUrl "https://codeberg.org/OpenRGB/OpenRGB/releases/download/release_candidate_1.0rc3.1/OpenRGB_1.0rc3.1_Windows_64_5e81e26.msi"

[Setup]
AppId={{6C1F3B7A-2E54-4F0B-9B7E-5A2D8C4E1F90}
AppName=RAVE
AppVersion={#AppVersion}
AppVerName=RAVE {#AppVersion}
AppPublisher=lolwuz
AppPublisherURL=https://github.com/lolwuz/rave
AppSupportURL=https://github.com/lolwuz/rave/issues
DefaultDirName={localappdata}\Programs\RAVE
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=Output
OutputBaseFilename=RAVE-Setup-{#AppVersion}
SetupIconFile=..\wled_audio\RAVE.ico
UninstallDisplayIcon={app}\RAVE.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"; Flags: unchecked
Name: "openrgb"; Description: "Download and install OpenRGB, so your PC's RGB (GPU, motherboard, fans, RAM) can join the show. Asks for admin rights."; GroupDescription: "Optional:"; Flags: unchecked

[Files]
Source: "..\dist\RAVE\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\RAVE"; Filename: "{app}\RAVE.exe"; Comment: "Concert light show for your WLED strips"
Name: "{autodesktop}\RAVE"; Filename: "{app}\RAVE.exe"; Tasks: desktopicon

[Registry]
; "Start with Windows" (set from RAVE's settings) is removed on uninstall
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: none; ValueName: "RAVE"; Flags: uninsdeletevalue dontcreatekey

[Run]
Filename: "msiexec.exe"; Parameters: "/i ""{tmp}\OpenRGB.msi"" /passive"; StatusMsg: "Installing OpenRGB…"; Tasks: openrgb; Check: OpenRGBDownloaded; Flags: shellexec waituntilterminated; Verb: "runas"
Filename: "{app}\RAVE.exe"; Description: "Start RAVE"; Flags: nowait postinstall skipifsilent
Filename: "{app}\RAVE.exe"; Flags: nowait; Check: IsAppUpdate

[UninstallDelete]
; AI models RAVE downloaded after install
Type: filesandordirs; Name: "{app}\_internal\models"

[Code]
var
  DownloadPage: TDownloadWizardPage;

function IsAppUpdate: Boolean;
begin
  Result := WizardSilent and (StrToIntDef(ExpandConstant('{param:RAVEUPDATE|0}'), 0) > 0);
end;

function OpenProcess(Access: Cardinal; Inherit: Boolean; PID: Cardinal): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(Handle: THandle; Milliseconds: Cardinal): Cardinal;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(Handle: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';

function InitializeSetup: Boolean;
var
  Process: THandle;
begin
  Result := True;
  if IsAppUpdate then
  begin
    { Give RAVE time to save its settings and songs and unlock its DLLs. }
    Process := OpenProcess($00100000, False, StrToInt(ExpandConstant('{param:RAVEUPDATE}')));
    if Process <> 0 then
    begin
      Result := WaitForSingleObject(Process, 60000) = 0;
      CloseHandle(Process);
      if not Result then
        MsgBox('RAVE is still running. Please close it and retry the update.', mbError, MB_OK);
    end;
  end;
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage('Downloading OpenRGB', 'Getting the OpenRGB installer from codeberg.org…', nil);
end;

function OpenRGBDownloaded: Boolean;
begin
  Result := FileExists(ExpandConstant('{tmp}\OpenRGB.msi'));
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpReady) and WizardIsTaskSelected('openrgb') then
  begin
    DownloadPage.Clear;
    DownloadPage.Add('{#OpenRGBUrl}', 'OpenRGB.msi', '');
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
      except
        SuppressibleMsgBox('OpenRGB could not be downloaded (' + GetExceptionMessage + ').' + #13#10 +
          'RAVE will still be installed. You can get OpenRGB later from openrgb.org.', mbInformation, MB_OK, IDOK);
      end;
    finally
      DownloadPage.Hide;
    end;
  end;
end;
