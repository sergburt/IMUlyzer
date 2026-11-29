@echo off
setlocal
set "APP_ROOT=%~dp0"
if not exist "%APP_ROOT%.venv\Scripts\python.exe" (
  echo Virtual environment is missing. Run install.ps1 first.
  exit /b 1
)
set "PYTHONPATH=%APP_ROOT%src"
"%APP_ROOT%.venv\Scripts\python.exe" -m cervical_imu_lab --repo-root "%APP_ROOT%.." %*
exit /b %ERRORLEVEL%

