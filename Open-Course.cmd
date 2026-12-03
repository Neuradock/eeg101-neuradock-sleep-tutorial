@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "COURSE_PYTHON=.venv\Scripts\python.exe"
set "COURSE_VSCODE="
set "FIRST_NOTEBOOK=%CD%\lesson01_reading_sleep_eeg\Lesson01_Reading_Sleep_EEG.ipynb"

for /f "delims=" %%I in ('where.exe code.cmd 2^>nul') do if not defined COURSE_VSCODE set "COURSE_VSCODE=%%I"
if not defined COURSE_VSCODE if exist "%LOCALAPPDATA%\Programs\Microsoft VS Code\bin\code.cmd" set "COURSE_VSCODE=%LOCALAPPDATA%\Programs\Microsoft VS Code\bin\code.cmd"
if not defined COURSE_VSCODE if exist "%ProgramFiles%\Microsoft VS Code\bin\code.cmd" set "COURSE_VSCODE=%ProgramFiles%\Microsoft VS Code\bin\code.cmd"
if not defined COURSE_VSCODE goto missing_vscode
if not exist "%FIRST_NOTEBOOK%" goto missing_notebook

if exist "%COURSE_PYTHON%" goto check_dependencies
where py.exe >nul 2>&1
if errorlevel 1 goto system_python
py -3.12 -c "pass" >nul 2>&1
if errorlevel 1 goto system_python
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto check_dependencies

:system_python
python.exe -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if errorlevel 1 goto missing_python
python.exe -m venv .venv
if errorlevel 1 goto failed

:check_dependencies
"%COURSE_PYTHON%" -c "import sys; from importlib.metadata import distributions; installed = {d.metadata['Name'].lower(): d.version for d in distributions() if d.metadata['Name']}; sys.exit(any(installed.get(name.lower()) != version for name, version in (line.strip().split('==') for line in open('requirements.txt', encoding='utf-8') if '==' in line)))"
if not errorlevel 1 goto launch
"%COURSE_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed

:launch
call "%COURSE_VSCODE%" --new-window "%CD%" "%FIRST_NOTEBOOK%"
if errorlevel 1 goto failed
popd
exit /b 0

:missing_python
echo Install Python 3.12 and then reopen this file.
goto failed

:missing_vscode
echo Install Visual Studio Code or add its bin folder to PATH, then reopen this file.
goto failed

:missing_notebook
echo Keep this launcher in the course folder next to the three lesson folders.

:failed
echo The course did not start. See the message above and the README.
popd
pause
exit /b 1
