@echo off
REM Feature-group importance by retraining (paper Section 3.2): EEG bands, scalp regions and eye feature types are removed
REM one at a time and the model of that modality is retrained (320 TabM runs, about 1.5 days, 4 workers). Resumable: to pause, close ALL windows; double-click again to continue.
REM Needs cache\X.npy (from run_all.bat; on the authors' PC it is copied from the original v29 run) -> results\IMPORTANCE.md
cd /d "%~dp0"
setlocal
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
%PY% -u step0_index.py || goto :fail
%PY% -u exp_importance.py check || %PY% -u verify_against_original.py --import-predictions
%PY% -u exp_importance.py check || goto :fail
start "importance worker 2" /low /min cmd /c "%PY% -u exp_importance.py"
start "importance worker 3" /low /min cmd /c "%PY% -u exp_importance.py"
start "importance worker 4" /low /min cmd /c "%PY% -u exp_importance.py"
%PY% -u exp_importance.py
%PY% -u wait_workers.py exp || goto :fail
%PY% -u exp_importance.py
%PY% -u exp_importance.py report || goto :fail
echo IMPORTANCE DONE - see results\IMPORTANCE.md in the output folder
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
