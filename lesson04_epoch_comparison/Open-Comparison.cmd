@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "LESSON04_REPORT=%~dp0Night5_Epoch_Comparison.html"
if not exist "%LESSON04_REPORT%" goto missing_report

for %%I in (
    "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
    "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
    "%LocalAppData%\Microsoft\Edge\Application\msedge.exe"
    "%ProgramFiles%\Google\Chrome\Application\chrome.exe"
    "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
    "%LocalAppData%\Google\Chrome\Application\chrome.exe"
) do if exist "%%~I" (
    start "" "%%~I" "%LESSON04_REPORT%"
    exit /b
)

echo Open the following file from a current browser using Ctrl+O.
echo "%LESSON04_REPORT%"
pause
exit /b 1

:missing_report
echo Keep this launcher next to Night5_Epoch_Comparison.html.
pause
exit /b 1
