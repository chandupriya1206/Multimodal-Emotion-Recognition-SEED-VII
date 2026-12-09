@echo off
REM Control for the unseen-clip drop (paper Section 3.5): the unseen-clip models (60 training clips) are retrained and also scored on
REM the 60 clips they were trained on, and compared with the main LOSO models (80 clips) on the same clips (60 TabM runs, ~4-5 h).
REM Waits until run_importance.bat has written results\IMPORTANCE.md, so both can be started now. Resumable. -> results\DATASIZE.md
cd /d "%~dp0"
setlocal
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
:waitimp
if exist "outputs\results\IMPORTANCE.md" goto :go
echo %time% waiting for run_importance.bat to finish (results\IMPORTANCE.md)...
timeout /t 600 /nobreak >nul
goto waitimp
:go
%PY% -u exp_datasize.py check || %PY% -u verify_against_original.py --import-predictions
%PY% -u exp_datasize.py check || goto :fail
start "datasize worker 2" /low /min cmd /c "%PY% -u exp_datasize.py"
start "datasize worker 3" /low /min cmd /c "%PY% -u exp_datasize.py"
start "datasize worker 4" /low /min cmd /c "%PY% -u exp_datasize.py"
%PY% -u exp_datasize.py
%PY% -u wait_workers.py exp || goto :fail
%PY% -u exp_datasize.py
%PY% -u exp_datasize.py report || goto :fail
echo DATA-SIZE CONTROL DONE - see results\DATASIZE.md in the output folder
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
