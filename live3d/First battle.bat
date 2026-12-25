@echo off
cd /d "%~dp0"
python app.py --battle
if errorlevel 1 pause
