@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo Starting StoryRAM Story Studio on http://localhost:8000 ...
echo Press Ctrl+C to stop.
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
