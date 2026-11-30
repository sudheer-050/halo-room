# Builds packaging\dist\Halo Room\ (the program) and packaging\Halo-Room-Setup-<version>.exe (the installer).
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File packaging\build.ps1
$ErrorActionPreference = "Stop"
$version = (Get-Content packaging\VERSION).Trim()
.venv\Scripts\python packaging\make_icon.py | Out-Null
.venv\Scripts\python -m PyInstaller --noconfirm --clean --name "Halo Room" --noconsole `
  --distpath packaging\dist --workpath packaging\build --specpath packaging `
  --icon "$PWD\packaging\app.ico" `
  --add-data "$PWD\packaging\app.ico;." `
  --add-data "$PWD\static;static" `
  --add-data "$PWD\halo\stem_worker.py;halo" `
  --add-data "$PWD\stems_lib;stems_lib" `
  --collect-submodules halo --collect-submodules winrt --collect-submodules uvicorn `
  --collect-all webview --hidden-import pystray._win32 --hidden-import comtypes.stream `
  --exclude-module torch --exclude-module matplotlib --exclude-module pytest --exclude-module IPython `
  --paths "$PWD" packaging\launcher.py
if ($LASTEXITCODE -ne 0) { throw "app build failed" }
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" /Q "/DAppVersion=$version" packaging\installer.iss
if ($LASTEXITCODE -ne 0) { throw "installer build failed" }
Get-Item "packaging\Halo-Room-Setup-$version.exe"
