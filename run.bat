@echo off
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\python -m pip install -q -r requirements.txt
)
:again
.venv\Scripts\python app.py
if errorlevel 1 (
  echo Halo Room stopped unexpectedly, restarting in 3 seconds...
  timeout /t 3 /nobreak >nul
  goto again
)
