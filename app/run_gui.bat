@echo off
REM Double-click to start HemiSight (Windows)
cd /d "%~dp0"
python app.py %*
if errorlevel 1 pause
