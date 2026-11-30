; Halo Room installer (Inno Setup 6). Built by packaging\build.ps1, which passes /DAppVersion=x.y.z
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{D5C7557F-0A50-496F-B9A4-0BF6B0697560}
AppName=Halo Room
AppVersion={#AppVersion}
AppVerName=Halo Room {#AppVersion}
AppPublisher=Sudheer Kumar Gandiboyana
AppPublisherURL=https://github.com/sudheer-050/halo-room
DefaultDirName={localappdata}\Programs\Halo Room
DefaultGroupName=Halo Room
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=.
OutputBaseFilename=Halo-Room-Setup-{#AppVersion}
SetupIconFile=app.ico
UninstallDisplayIcon={app}\Halo Room.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "startup"; Description: "Start Halo Room when I sign in to Windows"; GroupDescription: "Shortcuts:"; Flags: unchecked

[Files]
Source: "dist\Halo Room\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Halo Room"; Filename: "{app}\Halo Room.exe"
Name: "{group}\Uninstall Halo Room"; Filename: "{uninstallexe}"
Name: "{userdesktop}\Halo Room"; Filename: "{app}\Halo Room.exe"; Tasks: desktopicon
Name: "{userstartup}\Halo Room"; Filename: "{app}\Halo Room.exe"; Tasks: startup

[Run]
Filename: "{app}\Halo Room.exe"; Description: "Open Halo Room"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{sys}\taskkill.exe"; Parameters: "/F /IM ""Halo Room.exe"""; Flags: runhidden; RunOnceId: "StopHaloRoom"
