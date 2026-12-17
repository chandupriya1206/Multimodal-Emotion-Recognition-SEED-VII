@echo off
REM Run after main and auxiliary experiments. Stops on the first failed report.
cd /d "%~dp0"
setlocal
if not defined PY if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
for %%S in (fig1_pipeline fig2_per_participant fig3_confusion_table5 fig4_valence_arousal fig5_seen_vs_unseen analysis_fusion signatures intensity label_shuffle_test) do (
  %PY% -u %%S.py || goto :fail
)
for %%E in (exp_supplied_features exp_ablation exp_tuning exp_smoothing exp_protocols) do (
  %PY% -u %%E.py report || goto :fail
)
echo Done.
pause
exit /b 0
:fail
echo STOPPED - inspect errors above.
pause
exit /b 1
