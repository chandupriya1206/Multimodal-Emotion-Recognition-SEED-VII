@echo off
REM Run-to-run variability (paper Section 3.1): the main LOSO models (EEG, eye, early fusion) retrained with two further seed sets
REM (120 TabM runs, ~8 h, 4 workers - run overnight). Resumable: to pause, close ALL windows; double-click again to continue.
REM Waits until run_eyesess_preview.bat has written outputs_eyesess\results\REPORT.md, so it can be started now. -> results\SEEDS.md
cd /d "%~dp0"
setlocal
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
:waitnorm
if exist "outputs_eyesess\results\REPORT.md" goto :go
echo %time% waiting for run_eyesess_preview.bat to finish (outputs_eyesess\results\REPORT.md)...
timeout /t 300 /nobreak >nul
goto waitnorm
:go
%PY% -u exp_seeds.py check || goto :fail
start "seeds worker 2" /low /min cmd /c "%PY% -u exp_seeds.py"
start "seeds worker 3" /low /min cmd /c "%PY% -u exp_seeds.py"
start "seeds worker 4" /low /min cmd /c "%PY% -u exp_seeds.py"
%PY% -u exp_seeds.py
%PY% -u wait_workers.py exp || goto :fail
%PY% -u exp_seeds.py
%PY% -u exp_seeds.py report || goto :fail
echo SEEDS DONE - see results\SEEDS.md in the output folder
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
