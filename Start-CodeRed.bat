@echo off
rem Starts the CODE RED desktop app. Double-click this file.
title CODE RED
cd /d "%~dp0"

where npm >nul 2>nul
if errorlevel 1 (
  echo Node.js is not installed. Get it from https://nodejs.org and run this again.
  pause
  exit /b 1
)

if not exist "node_modules\electron\dist\electron.exe" (
  echo First run: installing dependencies, this takes a minute...
  call npm install
  if errorlevel 1 (
    echo npm install failed. Check your internet connection and try again.
    pause
    exit /b 1
  )
)

rem Dataset export (View > Dataset export) needs Python packages; set them up once, if Python is installed.
if not exist "tools\groot_export\.venv\Scripts\python.exe" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python not found: the app runs, but "Generate dataset" needs Python 3 from https://python.org
  ) else (
    echo First run: setting up Python for the dataset export, this takes a minute...
    python -m venv tools\groot_export\.venv
    tools\groot_export\.venv\Scripts\python.exe -m pip install -q -r tools\groot_export\requirements.txt
    if errorlevel 1 echo Python setup failed; "Generate dataset" will say what is missing.
  )
)

call npm start
if errorlevel 1 pause
