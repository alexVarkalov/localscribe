@echo off
rem LocalScribe launcher.
rem   start.bat            - run by hand (window stays open on error)
rem   start.bat --service  - run from Task Scheduler (never waits for a key press)
chcp 65001 >nul
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONUTF8=1
if /i "%~1"=="--service" set LOCALSCRIBE_NOPAUSE=1
if not exist ".venv\Scripts\python.exe" (
  echo [LocalScribe] .venv not found. See README.md, section "Installation".
  if "%LOCALSCRIBE_NOPAUSE%"=="" pause
  exit /b 1
)
".venv\Scripts\python.exe" -m app
set RC=%ERRORLEVEL%
if not "%RC%"=="0" (
  echo [LocalScribe] Server stopped with an error. See logs\localscribe.log
  if "%LOCALSCRIBE_NOPAUSE%"=="" pause
)
exit /b %RC%
