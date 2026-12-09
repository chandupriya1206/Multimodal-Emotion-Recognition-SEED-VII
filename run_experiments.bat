@echo off
REM Additional training experiments (after run_all.bat). Resumable: close all windows to pause, double-click again to continue.
REM Three workers per experiment share the GPU (lock files), then the report is written.
cd /d "%~dp0"
setlocal
if not defined PY if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
set OMP_NUM_THREADS=2
for %%E in (exp_supplied_features exp_ablation exp_tuning exp_smoothing exp_protocols) do (
  start "%%E worker 2" /low /min cmd /c "%PY% -u %%E.py"
  start "%%E worker 3" /low /min cmd /c "%PY% -u %%E.py"
  %PY% -u %%E.py
  %PY% -u wait_workers.py exp || goto :fail
  %PY% -u %%E.py
  %PY% -u %%E.py report
)
echo ALL EXPERIMENTS DONE - see the results folder
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
