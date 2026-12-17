@echo off
REM Writes the result tables of the finished experiments from the saved predictions (no training, ~1-2 min).
cd /d "%~dp0"
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
for %%E in (exp_protocols exp_supplied_features exp_ablation exp_tuning exp_smoothing) do %PY% -u %%E.py report
echo REPORTS DONE - see outputs\results
pause
