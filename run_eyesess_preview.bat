@echo off
REM PREVIEW of the alternative pipeline (eye features normalised per participant x session; sensitivity analysis, Section 2.4).
REM Writes ONLY to outputs_eyesess\ - the main results in outputs\ are not touched. Retrains EEG + eye and eye-only models for both
REM protocols (80 TabM runs, ~5 h, 4 workers); EEG-only predictions are copied from the main run (unchanged). Resumable.
REM -> outputs_eyesess\results\REPORT.md (same tables as the main report)
cd /d "%~dp0"
setlocal
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
%PY% -u make_eyesess.py "%~dp0outputs_eyesess" || goto :fail
set SEED7_OUT=%~dp0outputs_eyesess
for %%P in (loso unseen) do (
  start "eyesess %%P worker 2" /low /min cmd /c "%PY% -u step4_train.py %%P eeg_eye,eye"
  start "eyesess %%P worker 3" /low /min cmd /c "%PY% -u step4_train.py %%P eeg_eye,eye"
  start "eyesess %%P worker 4" /low /min cmd /c "%PY% -u step4_train.py %%P eeg_eye,eye"
  %PY% -u step4_train.py %%P eeg_eye,eye
  %PY% -u wait_workers.py %%P || goto :fail
)
%PY% -u step5_report.py || goto :fail
echo PREVIEW DONE - see outputs_eyesess\results\REPORT.md
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above
pause
