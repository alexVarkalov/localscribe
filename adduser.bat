@echo off
rem Add a LocalScribe user or change their password:  adduser.bat NAME
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -m app adduser %*
