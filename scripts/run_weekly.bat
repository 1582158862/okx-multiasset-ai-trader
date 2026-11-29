@echo off
REM Run one weekly analysis cycle. Auto-locates the project and captures crashes.
cd /d "%~dp0.."
if not exist logs mkdir logs
echo ===== RUN %date% %time% ===== >> logs\weekly_task.log
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m src.main run >> logs\weekly_task.log 2>&1
) else (
    python -m src.main run >> logs\weekly_task.log 2>&1
)
echo ===== EXIT %errorlevel% %date% %time% ===== >> logs\weekly_task.log
