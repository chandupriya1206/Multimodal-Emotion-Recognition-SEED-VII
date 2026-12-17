@echo off
REM Authors only: reproduces every table and figure from the ORIGINAL saved predictions (no training). ORIG_ROOT = folder with the
REM original experiment folders (seed_embc_v1, v17, v29, v30, v31, v35-v39); default SEED_ROOT.
cd /d "%~dp0"
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
%PY% -u step0_index.py
%PY% -u verify_against_original.py --import-predictions
%PY% -u step5_report.py
%PY% -u checks.py
call make_figures_tables.bat
