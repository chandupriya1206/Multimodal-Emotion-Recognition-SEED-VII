# Cross-subject seven-emotion recognition from EEG and eye movements (SEED-VII)

Code for the paper *Cross-Subject Seven-Emotion Recognition from EEG and Eye Movements: Feature Engineering, Late Fusion, and
Generalisation to Unseen Stimuli* *[authors, journal, DOI - to be filled in]*.

Seven emotions (happiness, surprise, neutral, sadness, disgust, fear, anger), 20 participants, 80 video clips. Every table and figure
of the paper is produced by one script in this folder (map in section 4).

## 1. Data

SEED-VII is available from the BCMI laboratory, Shanghai Jiao Tong University (https://bcmi.sjtu.edu.cn/home/seed/), under its licence;
it is **not** included here. Set the paths in `config.py` (or the environment variables named there):

| config name | content |
|---|---|
| `RAW_EEG` | raw EEG `.cnt` files (`<participant>_<date>_<session>.cnt`) |
| `RAW_EYE` | raw eye-tracking `.tsv` exports |
| `EEG_FEAT`, `EYE_FEAT` | feature `.mat` files supplied with the dataset (window index, supplied DE-LDS and eye features) |
| `CONT_DIR` | continuous intensity ratings `.mat` |
| `SAVE_INFO` | trigger csv files (two recordings need them) |

`channel_62_pos.locs` (electrode positions) is included. All outputs go to `outputs/` (or the folder in `SEED7_OUT`).

## 2. Install

Python 3.11; exact versions in `requirements.txt` (install the CUDA build of torch first, see the file). A GPU is recommended for training.

## 3. Run

| file | what it does | time (one GPU) |
|---|---|---|
| `run_all.bat` | main pipeline: steps 0-5 + checks (features, LOSO and unseen-clip models, Table 2) | ~1 day |
| `run_experiments.bat` | the additional training experiments (Tables 3, 4, 6; Sections 3.2, 3.9) | several days |
| `make_figures_tables.bat` | every figure and the remaining tables and numbers, from the saved predictions (no training) | ~15 min |
| `reproduce_tables.bat` | authors only: everything above from the ORIGINAL saved predictions, without training | ~20 min |
| `run_no_ica.bat` | ablation without ICA: EEG features without the ICA step, EEG and early-fusion models retrained (Section 3.2) | ~half a day |
| `run_classifiers.bat` | classifier comparison: logistic regression, boosted trees, plain MLP, MLP + embeddings on the same features (Section 3.2) | ~half a day |
| `run_importance.bat` | feature-group importance by retraining: EEG bands, scalp regions, eye feature types (Section 3.2) | ~1.5 days |
| `run_seeds.bat` | main LOSO models retrained with two further seed sets: run-to-run variability (Section 3.1) | ~8 h |
| `run_eye_norm.bat` | eye model with per-session normalisation of the eye features (Section 2.4) | ~40 min |
| `run_importance_eye.bat` | re-runs the blink, fixation and saccade groups after the corrected naming of the supplied eye features e12-e23 (`config.py`), then Figure 8 / Table S1 | ~1 h |
| `run_datasize.bat` | control: effect of training on 60 instead of 80 clips, on clips seen in training (Section 3.5) | ~4-5 h |
| `quick_check.bat` | authors only: steps 0-2 on one recording, compared with the original pipeline | 30-60 min |

On Linux or macOS run the Python commands listed in the `.bat` files. Training scripts are resumable and can run in several copies at
once (lock files). For a quick test: `SEED7_EPOCHS=1`, `SEED7_MEMBERS=2`, `SEED7_RUN=1` (train only participant 1 in `exp_*.py`).

## 4. Where each result comes from

| Paper | Script | Output (`outputs/results`, `outputs/figures`) |
|---|---|---|
| Methods 2.2-2.4: EEG cleaning, 620 EEG + 32 eye features, normalisation, LDS | `step0_index.py` ... `step3_assemble.py` | `cache/X.npy` |
| Methods 2.5: TabM and training recipe | `tabm_core.py`, `step4_train.py` | `predictions/` |
| Table 2; Section 3.1 | `step5_report.py`, `analysis_fusion.py` | `REPORT.md`, `FUSION_AND_PARTICIPANTS.md` |
| Figure 1 (pipeline diagram) | `fig1_pipeline.py` (no data needed) | `fig1_pipeline.png`, `fig1_pipeline.pdf` |
| Figure 2 | `fig2_per_participant.py` | `fig2_per_participant.png` |
| Table 3 | `exp_supplied_features.py`, then `exp_supplied_features.py report` | `TABLE3_SUPPLIED_FEATURES.md` |
| Section 3.2, sensitivity to model settings | `exp_tuning.py` (+ `report`) | `TUNING.md` |
| Table 4 | `exp_ablation.py` (+ `report`) | `TABLE4_ABLATION.md` |
| Section 3.5, training-set size control | `exp_datasize.py` (+ `report`), `run_datasize.bat` | `DATASIZE.md` |
| Section 3.2, importance of bands, regions and eye feature types | `exp_importance.py` (+ `report`), `run_importance.bat` | `IMPORTANCE.md` |
| Section 3.2, classifier comparison | `exp_classifiers.py` (+ `report`), `run_classifiers.bat` | `CLASSIFIERS.md` |
| Section 3.2, effect of ICA cleaning | `run_no_ica.bat` (`step1`/`step3` with `SEED7_NO_ICA=1`, then `exp_no_ica.py`) | `NO_ICA.md` |
| Section 3.2, smoothing order and scope; Section 3.9 | `exp_smoothing.py` (+ `report`) | `SMOOTHING.md` |
| Section 3.3 (error overlap, fusion rules) | `analysis_fusion.py` | `FUSION_AND_PARTICIPANTS.md` |
| Figure 3, Table 5, Section 3.4 | `fig3_confusion_table5.py` | `fig3_confusion.png`, `TABLE5_PER_EMOTION.md` |
| Figure 4 (illustration) | `fig4_valence_arousal.py` | `fig4_valence_arousal.png` |
| Figure 5, Section 3.5 | `fig5_seen_vs_unseen.py` | `fig5_seen_vs_unseen.png`, `SEEN_VS_UNSEEN.md` |
| Table 6 | `exp_protocols.py` (+ `report`) | `TABLE6_PROTOCOLS.md` |
| Figures 6, 7, 8; Table S1; Section 3.7 | `signatures.py` | `fig6_scalp_DE.png`, `fig7_scalp_other.png`, `fig8_eye_heatmap.png`, `SIGNATURES.md` |
| Figure 9, Figure S1, Section 3.8 (intensity) | `intensity.py` | `fig9_intensity.png`, `figS1_within_clip.png`, `INTENSITY.md` |
| Section 3.8 (participants, confidence) | `analysis_fusion.py` | `FUSION_AND_PARTICIPANTS.md` |
| Leakage check by label permutation | `label_shuffle_test.py` | `LABEL_SHUFFLE_TEST.md` |
| Leakage and reproduction checks | `checks.py` | PASS / FAIL list |

Shared code: `config.py` (paths and fixed settings), `splits.py` (fold definitions used by training and checks), `tabm_core.py` (model
and training), `exp_common.py` (experiment runner, metrics), `ana_common.py` (analysis helpers).

## 5. Protocol details

- **Leave-one-participant-out.** In each fold the test participant is never used for training, validation, feature bins or epoch choice.
  3 validation participants (fixed rotation, `splits.val_split`) choose the number of epochs (macro-F1, patience 15); the model is then
  retrained on all 19 participants and the test participant is predicted once. `splits.py` asserts this for every fold, `checks.py`
  re-checks every saved prediction file, and `label_shuffle_test.py` gives chance-level accuracy with permuted labels.
- **Unseen clips.** A fixed list of 20 test clips (`config.UNSEEN_CLIPS`) is removed from training and validation in every fold.
- **Normalisation uses the test participant's own unlabelled data** (z-score per participant x session for EEG, per participant for eye):
  an offline setting. No labels are involved.
- **Smoothing is offline**: the whole-clip LDS uses every window of the clip. `exp_smoothing.py` also reports a causal variant.
- **Late fusion has no fitted parameters**: normalised product of the three models' window probabilities.
- **Model selection.** Features, model and fusion were chosen during development with LOSO results, whose test sets include every clip.
  The unseen-clip protocol tests generalisation to new clips *after* this selection; it is not an untouched hold-out set.
- **Supplied eye features**: only e12-e23 are used; e00-e11 are smoothed over the clip and their light-reflex correction was fitted on
  all participants; e24-e32 give one value per clip.
- **Reproducibility.** Seeds are fixed (ICA 0, epoch selection 100 + fold, final model 200 + fold), but GPU training is not bit-exact:
  a re-run differs from the published numbers by a few tenths of a point. `checks.py` flags differences above 1 point.

## 6. Statistics

Participants are the unit of analysis: mean ± SD (n - 1); 95 % CIs by bootstrap over participants (10,000 resamples, seed 0) or, for
paired differences in Section 3.1, by the t distribution; paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon` defaults); Holm
correction within each family of planned comparisons; Bonferroni over features for the emotion signatures.

## Citation and licence

*[to be filled in]*
