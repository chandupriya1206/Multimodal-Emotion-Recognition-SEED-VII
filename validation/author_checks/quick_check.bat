@echo off
REM Quick check of the cleaned code against the original pipeline (~30-60 min): index, one EEG recording, one eye recording,
REM then the comparison with the original experiment folders. Run before the full pipeline.
cd /d "%~dp0"
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
%PY% -u step0_index.py
%PY% -u step1_eeg_features.py 1
%PY% -u step2_eye_features.py 1
%PY% -u verify_against_original.py
pause
