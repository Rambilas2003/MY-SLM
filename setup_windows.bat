@echo off
cd /d "%~dp0"
set "PYCMD=py -3.12"
%PYCMD% -c "import sys" >nul 2>nul
if errorlevel 1 set "PYCMD=python"
echo Using Python launcher: %PYCMD%
%PYCMD% -m venv .venv
if errorlevel 1 goto failed
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto failed
python -m pip install -r requirements.txt
if errorlevel 1 goto failed
python check_environment.py
if errorlevel 1 goto failed
echo.
echo Setup complete. Run: run_phase1.bat
pause
exit /b 0
:failed
echo Setup failed. See messages above and README.md.
pause
exit /b 1
