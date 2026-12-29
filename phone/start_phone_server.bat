@echo off
cd /d "%~dp0"
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo Starting StoryRAM phone server...
echo.
"%PY%" "%~dp0mobile_server.py" --checkpoint "%~dp0models\general_v2.pt" --tokenizer "%~dp0tokenizer_real.json" --new-tokens 350
echo.
echo Server stopped.
pause
