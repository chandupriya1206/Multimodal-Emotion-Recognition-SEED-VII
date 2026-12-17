@echo off
cd /d "%~dp0"
python reproduce.py run 3 %*
if errorlevel 1 (
  echo STOPPED - inspect the messages above.
  pause
  exit /b 1
)
exit /b 0
