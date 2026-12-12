; Crabbots Scout installer (Inno Setup 6). packaging/build_windows.py compiles it:
;   ISCC /DAppVersion=1.0.0 /DSourceDir=...\CrabbotsScout /DOutputDir=...\dist /DRepoDir=<project folder> installer.iss
;
; Per-user install (no administrator rights). The program goes to %LOCALAPPDATA%\Programs\Crabbots Scout; the user's
; videos, results and models go to a data folder the user picks (and can change later in Settings). The uninstaller
; never touches the data folder. The install is larger than 2 GB, so Setup comes as Setup.exe plus Setup-1.bin, -2.bin ...
; (keep them in one folder).

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\CrabbotsScout"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif
#ifndef RepoDir
  #define RepoDir ".."
#endif
#define AppName "Crabbots Scout"
#define Launcher "Crabbots Scout.exe"

[Setup]
AppId={{7B1E5F0C-4D0A-4F63-9C1B-2E6C8A4F9D31}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Crabbots
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
PrivilegesRequired=lowest
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
AppMutex=CrabbotsScoutApp
OutputDir={#OutputDir}
OutputBaseFilename=CrabbotsScout-{#AppVersion}-Setup
SetupIconFile={#RepoDir}\app\icon.ico
UninstallDisplayIcon={app}\{#Launcher}
UninstallDisplayName={#AppName}
InfoBeforeFile={#SourceDir}\README-WINDOWS.txt
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=8
DiskSpanning=yes
DiskSliceSize=2000000000
SlicesPerDisk=1
WizardStyle=modern
ShowLanguageDialog=no
; the program (about 7 GB) plus the models copied into the data folder at the first start (about 1.4 GB)
ExtraDiskSpaceRequired=1500000000

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#Launcher}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#Launcher}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Launcher}"; Description: "Start {#AppName}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

; Python writes its caches (__pycache__) next to the program: those go too. The data folder is never listed here.
[UninstallDelete]
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\frctrack"
Type: filesandordirs; Name: "{app}\config"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\seed"

[Code]
var
  DataPage: TInputDirWizardPage;

function LocationFile(): String;
begin
  Result := ExpandConstant('{userappdata}\Crabbots Scout\location.json');
end;

function JsonEscape(const S: String): String;
begin
  Result := S;
  StringChangeEx(Result, '\', '\\', True);
  StringChangeEx(Result, '"', '\"', True);
end;

// The data folder chosen at an earlier install, from the file the launcher reads (location.json).
function SavedDataFolder(): String;
var
  Raw: AnsiString;
  S: String;
  P: Integer;
begin
  Result := '';
  if not LoadStringFromFile(LocationFile(), Raw) then
    Exit;
  S := String(Raw);
  P := Pos('"data"', S);
  if P = 0 then
    Exit;
  Delete(S, 1, P + 5);
  P := Pos('"', S);
  if P = 0 then
    Exit;
  Delete(S, 1, P);
  P := Pos('"', S);
  if P = 0 then
    Exit;
  S := Copy(S, 1, P - 1);
  StringChangeEx(S, '\\', '\', True);
  Result := S;
end;

procedure InitializeWizard();
var
  Start: String;
begin
  DataPage := CreateInputDirPage(wpSelectDir, 'Where to keep your data',
    'Where should Crabbots Scout keep your matches and results?',
    'Your videos, the results and the models live in this folder. Allow about 2 GB for the models and about 1 GB for each ' +
    'match you process, on a drive with plenty of free space. You can change it later in Settings. ' +
    'To use another folder, click Browse.', False, '');
  DataPage.Add('');
  Start := SavedDataFolder();
  if Start = '' then
    Start := ExpandConstant('{%USERPROFILE}\Crabbots Scout data');
  if ExpandConstant('{param:DATA|}') <> '' then          // Setup.exe /DATA=D:\Scout data  (also for a silent install)
    Start := ExpandConstant('{param:DATA|}');
  DataPage.Values[0] := Start;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Folder, ProgDir: String;
  FreeMB, TotalMB: Cardinal;
begin
  Result := True;
  if CurPageID <> DataPage.ID then
    Exit;
  Folder := RemoveBackslashUnlessRoot(Trim(DataPage.Values[0]));
  if (Length(Folder) < 3) or (Folder[2] <> ':') then
  begin
    MsgBox('Give the full path of a folder, like D:\Scout data.', mbError, MB_OK);
    Result := False;
    Exit;
  end;
  ProgDir := AddBackslash(Lowercase(WizardDirValue));
  if Pos(ProgDir, AddBackslash(Lowercase(Folder))) = 1 then
  begin
    MsgBox('The data folder cannot be inside the program folder (' + WizardDirValue + '): uninstalling would remove it. ' +
      'Choose another folder.', mbError, MB_OK);
    Result := False;
    Exit;
  end;
  if GetSpaceOnDisk(ExtractFileDrive(Folder), True, FreeMB, TotalMB) and (FreeMB < 3000) then
    Result := MsgBox('Only ' + IntToStr(FreeMB div 1024) + ' GB are free on ' + ExtractFileDrive(Folder) +
      '. The models need about 2 GB and every match about 1 GB. Use this folder anyway?',
      mbConfirmation, MB_YESNO) = IDYES;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Folder: String;
  Lines: TArrayOfString;
begin
  if CurStep = ssPostInstall then
  begin
    Folder := RemoveBackslashUnlessRoot(Trim(DataPage.Values[0]));
    ForceDirectories(Folder);
    ForceDirectories(ExtractFilePath(LocationFile()));
    SetArrayLength(Lines, 1);
    Lines[0] := '{"data": "' + JsonEscape(Folder) + '"}';
    SaveStringsToUTF8File(LocationFile(), Lines, False);
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Folder: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Folder := SavedDataFolder();
    DeleteFile(LocationFile());
    RemoveDir(ExtractFilePath(LocationFile()));
    if (Folder <> '') and (not UninstallSilent) then
      MsgBox('Your matches and results in' + #13#10 + Folder + #13#10 + 'were not removed. Delete that folder yourself ' +
        'if you no longer need them.', mbInformation, MB_OK);
  end;
end;
