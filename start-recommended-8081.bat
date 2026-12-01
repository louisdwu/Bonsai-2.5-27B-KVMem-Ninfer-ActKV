@echo off
setlocal
cd /d "%~dp0"
echo [launcher] Starting Bonsai 2.5 27B (actkv-b16k + MTP draft=3 adaptive) on http://0.0.0.0:8081 (LAN-accessible) ...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-recommended-8081.ps1" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [launcher] Failed to start or exited with error code %RC%.
    echo [launcher] If GPU memory is low, close ffmpeg / games / heavy GPU apps and retry.
    pause
    exit /b %RC%
)
echo.
echo [launcher] Server stopped cleanly.
pause
