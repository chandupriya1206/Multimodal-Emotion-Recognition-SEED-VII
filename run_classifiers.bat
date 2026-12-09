@echo off
REM Classifier comparison (paper Section 3.2): logistic regression, gradient-boosted trees, plain MLP and MLP + embeddings on the same
REM 652 features, folds and validation participants as TabM. Resumable: to pause, close ALL windows; double-click again to continue.
REM Needs cache\X.npy (from run_all.bat; on the authors' PC it is copied from the original v29 run) -> results\CLASSIFIERS.md
cd /d "%~dp0"
setlocal
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
%PY% -u step0_index.py || goto :fail
%PY% -u exp_classifiers.py check || %PY% -u verify_against_original.py --import-predictions
%PY% -u exp_classifiers.py check || goto :fail
start "classifiers worker 2" /low /min cmd /c "%PY% -u exp_classifiers.py"
start "classifiers worker 3" /low /min cmd /c "%PY% -u exp_classifiers.py"
%PY% -u exp_classifiers.py
%PY% -u wait_workers.py exp || goto :fail
%PY% -u exp_classifiers.py
%PY% -u exp_classifiers.py report || goto :fail
echo CLASSIFIER COMPARISON DONE - see results\CLASSIFIERS.md in the output folder
endlocal
pause
goto :eof
:fail
echo STOPPED - see the messages above and logs\exp_errors.txt
pause
