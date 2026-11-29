@echo off
REM Start the 7x24 monitor daemon. Auto-locates the project from this script's path.
REM Uses the virtual environment if present, otherwise the python on PATH.
cd /d "%~dp0.."
if not exist logs mkdir logs
if exist ".venv\Scripts\pythonw.exe" (
    ".venv\Scripts\pythonw.exe" -m src.monitor.daemon
) else (
    pythonw -m src.monitor.daemon
)
