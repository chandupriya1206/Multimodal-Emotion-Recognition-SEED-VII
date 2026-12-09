@echo off
REM Every figure and the remaining tables / numbers from the saved predictions (no training). Run after run_all.bat and run_experiments.bat.
cd /d "%~dp0"
if exist "%~dp0..\seed_v1\Scripts\python.exe" set PY="%~dp0..\seed_v1\Scripts\python.exe"
if not defined PY set PY=python
echo Python: %PY%
for %%S in (fig2_per_participant fig3_confusion_table5 fig4_valence_arousal fig5_seen_vs_unseen analysis_fusion signatures intensity label_shuffle_test) do %PY% -u %%S.py
for %%E in (exp_supplied_features exp_ablation exp_tuning exp_smoothing exp_protocols) do %PY% -u %%E.py report
pause
