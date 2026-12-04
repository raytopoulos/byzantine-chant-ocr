@echo off
"%~dp0..\.venv\Scripts\python.exe" "%~dp0app.py" %*
rem Another program is using stdin and stdout: no pause, and no shell afterwards
if /i "%~1"=="--headless" exit /b %errorlevel%
if errorlevel 1 pause
cmd \k
