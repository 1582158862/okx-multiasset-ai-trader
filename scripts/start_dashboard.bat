@echo off
REM Start the local dashboard (http://127.0.0.1:8888). Auto-locates the project.
cd /d "%~dp0.."
if not exist logs mkdir logs
set NO_PROXY=127.0.0.1,localhost
if exist ".venv\Scripts\pythonw.exe" (
    ".venv\Scripts\pythonw.exe" -m src.dashboard
) else (
    pythonw -m src.dashboard
)
