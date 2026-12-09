@echo off
REM Full pipeline: index -> EEG features (CPU, hours) -> eye features -> assembly -> TabM (GPU, 3 workers per protocol) -> report -> checks.
REM Resumable: to pause, close ALL windows (this one and the minimised "TabM worker" windows); double-click again to continue.
REM Output folder: config.OUT (default .\outputs, or the SEED7_OUT environment variable). Set PY to your Python (default: python on PATH).
cd /d "%~dp0"
setlocal
if not defined PY if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
%PY% -u step0_index.py || goto :fail
%PY% -u step1_eeg_features.py || goto :fail
%PY% -u step2_eye_features.py || goto :fail
%PY% -u step3_assemble.py || goto :fail
for %%P in (loso unseen) do (
  start "TabM %%P worker 2" /low /min cmd /c "%PY% -u step4_train.py %%P"
  start "TabM %%P worker 3" /low /min cmd /c "%PY% -u step4_train.py %%P"
  %PY% -u step4_train.py %%P
  %PY% -u wait_workers.py %%P || goto :fail
)
%PY% -u step5_report.py || goto :fail
%PY% -u checks.py || goto :fail
echo ALL DONE - see results\REPORT.md in the output folder
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above
pause
