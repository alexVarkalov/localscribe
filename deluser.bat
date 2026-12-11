@echo off
rem Remove a LocalScribe user:  deluser.bat NAME
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -m app deluser %*
