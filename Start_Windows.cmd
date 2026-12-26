@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python -m local_ai_benchmark gui
) else (
  py -3 -m local_ai_benchmark gui
)
if errorlevel 1 pause
