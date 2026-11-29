@echo off
echo Stopping Monitor Daemon...

:: Kill pythonw processes running monitor daemon
:: Use wmic for more precise targeting
wmic process where "name='pythonw.exe' and commandline like '%%monitor%%'" call terminate 2>nul
wmic process where "name='python.exe' and commandline like '%%monitor.daemon%%'" call terminate 2>nul

echo Monitor daemon stopped.