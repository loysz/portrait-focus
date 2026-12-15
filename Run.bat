@echo off
setlocal
cd /d "%~dp0"
title Portrait Focus v9.0 - One Click Setup and Run
if exist .venv\Scripts\python.exe goto launch
py -3.12 -m venv .venv
if exist .venv\Scripts\python.exe goto launch
py -3.11 -m venv .venv
if exist .venv\Scripts\python.exe goto launch
where winget >nul 2>nul
if errorlevel 1 goto pythonerror
winget install --id Python.Python.3.12 -e --accept-package-agreements --accept-source-agreements
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
if not exist .venv\Scripts\python.exe goto pythonerror
:launch
.venv\Scripts\python.exe bootstrap.py
if errorlevel 1 goto error
exit /b 0
:pythonerror
echo Python 3.12 could not be located. Install from python.org or reopen Run.bat after installation.
:error
echo Setup or launch did not complete. Review the messages above.
pause
exit /b 1
