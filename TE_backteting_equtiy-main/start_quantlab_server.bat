@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE=python"
if exist "C:\data_anaylsts\python.exe" set "PY_EXE=C:\data_anaylsts\python.exe"

echo ============================================================================
echo   QUANTLAB / InfinityPool - Standalone Launcher
echo ============================================================================
echo Using Python: %PY_EXE%
echo.

REM Open dashboard in default browser after a short delay
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"

echo Starting QUANTLAB Server on http://127.0.0.1:8000 ...
echo Press Ctrl+C in this window to stop the server.
echo.
"%PY_EXE%" src\server.py
pause
