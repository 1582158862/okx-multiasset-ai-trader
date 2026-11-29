@echo off
REM Install Windows Scheduled Tasks. Run from any location; paths are derived
REM from this script's own folder (%~dp0), so no hard-coded absolute paths.
setlocal
set "PROJECT_DIR=%~dp0.."
set "MONITOR_BAT=%~dp0start_monitor.bat"
set "WEEKLY_BAT=%~dp0run_weekly.bat"

echo Installing scheduled tasks for okx-multiasset-ai-trader...
echo Project directory: %PROJECT_DIR%
echo.

REM 1. Monitor daemon - starts at logon (background, no window)
schtasks /create /tn "OKX-MultiAsset-Monitor" /tr "\"%MONITOR_BAT%\"" /sc ONLOGON /rl HIGHEST /f
if %errorlevel% equ 0 (
  echo [OK] Monitor daemon: runs at every logon
) else (
  echo [FAIL] Monitor daemon - try Run as Administrator
)

REM 2. Weekly analysis - Friday 21:00 (edit day/time in .env SCHEDULE_DAY/SCHEDULE_HOUR)
schtasks /create /tn "OKX-MultiAsset-Weekly" /tr "\"%WEEKLY_BAT%\"" /sc WEEKLY /d FRI /st 21:00 /rl HIGHEST /f
if %errorlevel% equ 0 (
  echo [OK] Weekly analysis: every Friday 21:00
) else (
  echo [FAIL] Weekly analysis - try Run as Administrator
)

echo.
echo Done. Start the monitor now with scripts\start_monitor.bat
echo To verify: schtasks /query /tn "OKX-MultiAsset-Monitor"
pause
