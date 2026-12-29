@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run setup_windows.bat first.
  pause
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
%PY% tokenizer_utils.py
if errorlevel 1 goto failed
%PY% train.py --steps 5 --batch-size 2 --seq-len 32
if errorlevel 1 goto failed
%PY% generate.py --checkpoint checkpoints/smoke.pt --tokenizer tokenizer.json --prompt "Machine learning" --new-tokens 15
if errorlevel 1 goto failed
echo.
echo Phase 1 smoke test complete.
pause
exit /b 0
:failed
echo A step failed. Please copy the error shown above.
pause
exit /b 1
