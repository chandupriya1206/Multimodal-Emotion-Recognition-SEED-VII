@echo off
cd /d "%~dp0"
setlocal
if not defined PY if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
%PY% -u extras\exp_unseen_norm.py build || goto :fail
start "unseen norm worker 2" /low /min cmd /c "%PY% -u extras\exp_unseen_norm.py"
%PY% -u extras\exp_unseen_norm.py || goto :fail
%PY% -u wait_workers.py exp || goto :fail
%PY% -u extras\exp_unseen_norm.py || goto :fail
%PY% -u extras\exp_unseen_norm.py report || goto :fail
echo Done. See outputs/results.
pause
exit /b 0
:fail
echo Stopped. Check logs.
pause
exit /b 1
