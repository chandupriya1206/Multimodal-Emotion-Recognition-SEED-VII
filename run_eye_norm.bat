@echo off
REM Check of the eye normalisation (paper Section 2.4): eye model retrained with the eye features z-scored per participant x session
REM instead of per participant (20 TabM runs on the eye model, ~30 min, 4 workers). Resumable. -> results\EYE_NORM.md
REM Waits until run_importance_eye.bat has finished (60 regrouped eye-importance runs), so it can be started now.
cd /d "%~dp0"
setlocal
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
:waitimp
%PY% -c "import glob,sys; d='outputs/predictions/exp/importance_eye_v2/'; sys.exit(0 if len(glob.glob(d+'eye_*_t??.npz'))>=60 and not glob.glob(d+'*.lock') else 1)" && goto :go
echo %time% waiting for run_importance_eye.bat to finish...
timeout /t 300 /nobreak >nul
goto waitimp
:go
%PY% -u exp_eye_norm.py check || goto :fail
start "eye-norm worker 2" /low /min cmd /c "%PY% -u exp_eye_norm.py"
start "eye-norm worker 3" /low /min cmd /c "%PY% -u exp_eye_norm.py"
start "eye-norm worker 4" /low /min cmd /c "%PY% -u exp_eye_norm.py"
%PY% -u exp_eye_norm.py
%PY% -u wait_workers.py exp || goto :fail
%PY% -u exp_eye_norm.py
%PY% -u exp_eye_norm.py report || goto :fail
echo EYE NORMALISATION CHECK DONE - see results\EYE_NORM.md
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
