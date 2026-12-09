@echo off
REM Eye model without whole-clip smoothing, LOSO and unseen clips (paper Sections 3.2 / 4.3): 40 eye-only TabM runs, ~1.5-2 h, 4 workers.
REM Resumable: to pause, close ALL its windows; double-click again to continue.
REM -> results\EYE_NOSMOOTH.md
cd /d "%~dp0"
setlocal
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
%PY% -u exp_eye_nosmooth.py check || goto :fail
start "eye-nosmooth worker 2" /low /min cmd /c "%PY% -u exp_eye_nosmooth.py"
start "eye-nosmooth worker 3" /low /min cmd /c "%PY% -u exp_eye_nosmooth.py"
start "eye-nosmooth worker 4" /low /min cmd /c "%PY% -u exp_eye_nosmooth.py"
%PY% -u exp_eye_nosmooth.py
%PY% -u wait_workers.py exp || goto :fail
%PY% -u exp_eye_nosmooth.py
%PY% -u exp_eye_nosmooth.py report || goto :fail
echo EYE NO-SMOOTHING CHECK DONE - see results\EYE_NOSMOOTH.md
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
