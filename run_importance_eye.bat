@echo off
REM Eye feature types with the corrected assignment of the supplied features e12-e23 (config.py, 17 Nov): the blink, fixation and
REM saccade groups are retrained (60 TabM runs on the eye model, ~1 h, 4 workers); pupil, gaze, recording and all EEG groups are reused.
REM Waits until run_datasize.bat has written results\DATASIZE.md, so it can be started now. Resumable.
REM -> results\IMPORTANCE.md (updated) and Figure 8 / Table S1 (signatures.py)
cd /d "%~dp0"
setlocal
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
:waitds
if exist "outputs\results\DATASIZE.md" goto :go
echo %time% waiting for run_datasize.bat to finish (results\DATASIZE.md)...
timeout /t 300 /nobreak >nul
goto waitds
:go
%PY% -u exp_importance.py check || goto :fail
start "eye-importance worker 2" /low /min cmd /c "%PY% -u exp_importance.py"
start "eye-importance worker 3" /low /min cmd /c "%PY% -u exp_importance.py"
start "eye-importance worker 4" /low /min cmd /c "%PY% -u exp_importance.py"
%PY% -u exp_importance.py
%PY% -u wait_workers.py exp || goto :fail
%PY% -u exp_importance.py
%PY% -u exp_importance.py report || goto :fail
%PY% -u signatures.py || goto :fail
echo EYE IMPORTANCE DONE - see results\IMPORTANCE.md, results\SIGNATURES.md and figures\fig8_eye_heatmap.png
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
