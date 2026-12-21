@echo off
cd /d "%~dp0"
python -B -m rinko --ui
if errorlevel 1 pause
