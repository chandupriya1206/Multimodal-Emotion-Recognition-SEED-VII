# A Framework for Cross-Subject Emotion Recognition from EEG and Eye-Tracking Data

Research implementation accompanying the manuscript by Chandu Priya Matavalam, Sagila Gangadharan Kutteri and Vinod A.P., prepared for *Electronics*. Manuscript DOI and bibliographic details will be added after publication.

The study uses 20 participants, 80 video clips and seven emotion classes in SEED-VII. The pipeline extracts 620 EEG and 32 eye features per four-second window and uses three TabM classifiers with decision-level late fusion. The primary evaluation is leave-one-subject-out (LOSO); the secondary evaluation holds out both participants and 20 clips.

## Data access

SEED-VII is distributed by BCMI Laboratory, Shanghai Jiao Tong University: https://bcmi.sjtu.edu.cn/home/seed/ . Obtain access directly from the dataset provider and comply with its access conditions. This repository does not distribute raw recordings, supplied feature files, continuous ratings, derived participant feature matrices or saved per-window predictions.

Configure `config.py` or its environment variables:

| Variable | Data required |
|---|---|
| `SEED_ROOT` | Dataset root |
| `SEED_RAW_EEG` | Raw EEG `.cnt` files |
| `SEED_RAW_EYE` | Raw eye-tracking `.tsv` files |
| `SEED_EEG_FEAT` | Official EEG feature `.mat` files |
| `SEED_EYE_FEAT` | Official eye feature `.mat` files |
| `SEED_CONT` | Continuous intensity rating `.mat` files |
| `SEED_SAVE_INFO` | Trigger CSV files needed for two recordings |
| `SEED_LOCS` | Electrode location file (default `channel_62_pos.locs`) |
| `SEED7_OUT` | Local generated output directory (default `outputs/`) |

## Environment and running the experiments

Python 3.11; see `requirements.txt` for the reported software versions. Install the CUDA build of PyTorch appropriate to the machine before installing the other requirements. These pinned versions describe the reported environment; a clean-environment installation has not yet been independently verified. A CUDA GPU is recommended. For a quick smoke test, use a separate output directory: reducing the number of epochs or members must not overwrite full-run results.

1. Run `run_all.bat` (index, EEG, eye, assembly, LOSO and unseen-clip training, report and checks).
2. Run `run_experiments.bat` for supplied features, feature ablation, nested tuning, smoothing and other evaluation protocols. See the additional launchers described below.
3. Run `make_figures_tables.bat` for figures and tables that depend on saved predictions. Run `sd_tables.bat` after all inputs to its report are present.
4. Run `run_unseen_norm.bat` after the main pipeline. The report can be regenerated using `unseen_norm_report.bat`.

The provided batch files are for Windows. On other operating systems, execute their Python commands in the same sequence. Experiments resume from existing local prediction files. Use **at most two training workers when GPU memory is limited**; the updated batch files cap the number of simultaneous training workers at two. Run experiments sequentially. For the auxiliary checks, run `run_importance.bat` → `run_datasize.bat` → `run_importance_eye.bat` → `run_eye_norm.bat`; run `run_eyesess_preview.bat` before `run_seeds.bat`. Training can take several days. `quick_check.bat`, `reproduce_tables.bat` and `verify_against_original.py` compare with original author-only experiment folders and are not needed for a clean reproduction. Their original folder references are retained for author checks.

## Map from the current manuscript to scripts

Report filenames emitted by some legacy scripts retain the earlier table numbering; use this map to identify their content rather than their numeric filenames.

| Manuscript | Source | Output or description |
|---|---|---|
| Table 1 (published work) | Manuscript references | Literature comparison, not generated |
| Table 2 (eye features) | `step2_eye_features.py`, `config.py` | Definitions, manually formatted |
| Figure 1 | `fig1_pipeline.py` | Updated method schematic (illustrative; no data required) |
| Table 3 | `step5_report.py`, `sd_tables.py` | `REPORT.md`, `SD_TABLES.md` |
| Figure 2 | `fig2_per_participant.py` | Participant window accuracy |
| Table 4 | `exp_supplied_features.py report`, `sd_tables.py` | `TABLE3_SUPPLIED_FEATURES.md` |
| Table 5 | `exp_ablation.py report`, `sd_tables.py` | `TABLE4_ABLATION.md` |
| Figure 3, Table 6 | `fig3_confusion_table5.py`, `sd_tables.py` | Confusion matrices and per-emotion recall |
| Figure 4 | `fig4_valence_arousal.py` | Illustrative valence/arousal space |
| Figure 5 | `fig5_seen_vs_unseen.py` | Held-out clips comparison |
| Table 7 | `extras/exp_unseen_norm.py` (original source); `run_unseen_norm.bat` and `unseen_norm_report.bat` | 60-clip standardisation sensitivity |
| Table 8 | `exp_protocols.py report`, `sd_tables.py` | `TABLE6_PROTOCOLS.md` |
| Figures 6–8, Table A1 | `signatures.py` | Scalp/eye signatures and `SIGNATURES.md` |
| Figures 9 and A1 | `intensity.py` | Intensity and within-clip analyses |
| Model tuning | `exp_tuning.py report` | `TUNING.md` |
| ICA ablation | `run_no_ica.bat`, `extras/ica_recall.py` | `NO_ICA.md`, `ICA_RECALL.md` |
| Feature-group importance | `run_importance.bat`, `run_importance_eye.bat` | `IMPORTANCE.md` |
| Classifier comparison | `run_classifiers.bat` | `CLASSIFIERS.md` |
| Data-size control | `run_datasize.bat` | `DATASIZE.md` |
| Additional sensitivity checks | `run_eye_norm.bat`, `run_eye_nosmooth.bat`, `run_eyesess_preview.bat`, `run_seeds.bat`, `exp_smoothing.py report` | Eye normalisation, smoothing and seed variability |
| Leakage diagnostics | `checks.py`, `label_shuffle_test.py` | Fold checks and chance-level test |

## Protocol and limitations

- `splits.py` defines all folds. In each fold, 16 participants train the preliminary model, 3 validation participants select epochs, and 19 train the final model. The held-out participant is excluded from classifier training and validation. In the unseen-clips protocol, the 20 selected clips are also excluded from classifier training and validation.
- EEG is resampled from 1000 to 500 Hz. ICA is fitted on the 250 Hz branch (1–100 Hz); the analysis branch is 200 Hz (0.1–70 Hz), with ICA applied before feature extraction.
- Raw eye features use group-mean imputation; the official e12–e23 features are zero-filled at import before standardisation. EEG is z-scored per participant/session and eye features per participant. The main pipeline uses each participant's unlabelled data from all clips (including held-out clips); whole-clip LDS smoothing is offline. The sensitivity analysis re-standardises the existing smoothed features from the 60 seen clips; previously mean-filled values are not recomputed. This is not a fully online evaluation.
- The code retains the original eye validity logic; the textual validity fallback depends on the pandas dtype. See `step2_eye_features.py`.
- The unseen-clip protocol is a secondary assessment after development on the SEED-VII benchmark, not an untouched external dataset.
- Late fusion is the normalised product of the three model probabilities; no fusion weights are fitted. Fixed seeds are used, but GPU results need not be bit-exact. `checks.py` checks prediction row alignment and flags accuracy deviations exceeding one percentage point. Historic prediction files omit some training-provenance metadata; the checks explicitly report this.
- Statistical analyses use participants as the unit of analysis where specified; paired differences use participant-wise Wilcoxon tests, with Holm correction within planned families and bootstrap confidence intervals where reported.

## Citation and code reuse

Please cite the manuscript and the original SEED-VII dataset publication. The authors will update bibliographic details after publication. Dataset access is separate from source-code access. A source-code licence is pending author/institution approval; no new licence is asserted by this README. Do not infer permission to redistribute the dataset from this repository.
