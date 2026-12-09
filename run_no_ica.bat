@echo off
REM Ablation without ICA (paper Section 3.2). Resumable: to pause, close ALL windows; double-click again to continue.
REM  1. index + main LOSO predictions (imported from the original v29 run if this folder has none) + eye features
REM  2. EEG features WITHOUT ICA (cache\eeg_features_noica) and X_noica.npy - CPU, a few hours
REM  3. TabM LOSO for EEG (620) and early fusion (652) on X_noica - GPU, 3 workers, about 10-12 h
REM  4. results\NO_ICA.md
cd /d "%~dp0"
setlocal
if not defined PY if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
%PY% -u step0_index.py || goto :fail
%PY% -u exp_no_ica.py check || %PY% -u verify_against_original.py --import-predictions
%PY% -u exp_no_ica.py check || goto :fail
%PY% -u step2_eye_features.py || goto :fail
set SEED7_NO_ICA=1
%PY% -u step1_eeg_features.py || goto :fail
%PY% -u step3_assemble.py || goto :fail
set SEED7_NO_ICA=
start "no-ICA worker 2" /low /min cmd /c "%PY% -u exp_no_ica.py"
start "no-ICA worker 3" /low /min cmd /c "%PY% -u exp_no_ica.py"
%PY% -u exp_no_ica.py
%PY% -u wait_workers.py exp || goto :fail
%PY% -u exp_no_ica.py
%PY% -u exp_no_ica.py report || goto :fail
echo NO-ICA ABLATION DONE - see results\NO_ICA.md in the output folder
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
