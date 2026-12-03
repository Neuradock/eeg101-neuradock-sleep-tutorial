@echo off
setlocal EnableExtensions DisableDelayedExpansion
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Publish-to-GitHub.ps1" %*
set "PUBLISH_RESULT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %PUBLISH_RESULT%
