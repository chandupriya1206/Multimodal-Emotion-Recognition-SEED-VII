@echo off
cd /d "%~dp0"
setlocal
if not defined PY if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
%PY% -u extras\exp_unseen_norm.py report
pause
