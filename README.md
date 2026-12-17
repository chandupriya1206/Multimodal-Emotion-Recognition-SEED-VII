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
| `SEED7_OUT` | Local output directory (numbered launchers use `work/outputs/`; original scripts default to `outputs/` in their execution directory) |

## Environment and running the experiments

Use Python 3.11 and the reported versions in `requirements.txt`. Install the CUDA build of PyTorch appropriate to your hardware first, then install the remaining dependencies. A CUDA GPU is recommended; training may take several days. A fresh-environment installation and end-to-end result reproduction have not yet been independently verified.

### Run in this order (Windows)

From an activated Python environment, open Command Prompt in the repository root. Set the dataset paths in `config.py` or the environment variables above, using absolute paths. Run one stage at a time; do not start the next until the previous stage has successfully finished. The original batch files pause for interaction during execution.

| Step | Command | Purpose |
|---|---|---|
| 01 | `01_run_main_pipeline.bat` | Indexing, EEG and eye feature extraction, feature assembly, LOSO and unseen-clip training, main report and checks |
| 02 | `02_run_additional_experiments.bat` | Supplied features, feature ablation, tuning, smoothing and evaluation protocols |
| 03 | `03_run_sensitivity_analyses.bat` | Unseen-clip normalisation, ICA ablation/recall, feature-group importance, data-size control, eye normalisation, no smoothing, classifier comparison and seed variability |
| 04 | `04_generate_figures_and_tables.bat` | Figures, statistical analysis, manuscript tables and validation reports |

Run `python reproduce.py plan` to see the full command order without running any experiment. To run a single existing stage-03 experiment after its prerequisites are complete, use, for example, `03_run_sensitivity_analyses.bat --only run_unseen_norm.bat`. Use the same environment and output directory throughout. The legacy batch files can report failures without returning a nonzero status, so inspect their output and reports before continuing. The new launcher checks the presence of prerequisite and expected report files, not their completeness or numeric equivalence.

### Repository structure

- `pipeline/`: original six main processing/training/report scripts, Step 0 through Step 5.
- `experiments/`: original model comparisons, controls and sensitivity analyses.
- `figures/`: original figure-generation scripts and the previously supplied pipeline diagram (`assets/`).
- `statistical_analysis/`: fusion, intensity, EEG/eye signatures, ICA recall and statistical table code.
- `utils/`: shared models, feature processing, splits, helpers and electrode locations.
- `validation/`: original leakage diagnostics, alignment and author-only checks.
- `launchers/`: original Windows batch scripts. Use the numbered launchers at the repository root, not these files directly.

To preserve the original imports and relative paths, `reproduce.py` builds a git-ignored `work/` folder with the exact original execution layout. It copies and byte-verifies the 65 original non-documentation files using `source_map.json`. It never copies data, predictions or generated results from another experiment. Run `python reproduce.py prepare` to prepare the layout without training. Edit `config.py` in the repository root, not its generated copy under `work/`.

The numbered launchers intentionally keep local outputs in `work/outputs/` (alternative eye-session outputs in `work/outputs_eyesess/`); unset a custom `SEED7_OUT` environment variable before running them. This preserves original hard-coded relative paths. Existing outputs outside `work/` are not moved or overwritten. On other operating systems, run `python reproduce.py prepare`, change into `work/`, and run the original Python commands from the corresponding batch scripts in the documented order. For author-only comparisons (`quick_check.bat`, `reproduce_tables.bat`, `verify_against_original.py`), the original folder references remain unchanged. They are not required for clean reproduction.

All original scientific Python files, original launchers, configuration defaults, requirements and existing figure assets are retained byte-for-byte in the reorganised source tree. Only the repository organisation, documentation, ignore rules and new execution entry points have changed. No model has been retrained as part of the reorganisation.

## Map from the current manuscript to scripts

Report filenames emitted by some legacy scripts retain the earlier table numbering; use this map to identify their content rather than their numeric filenames. Paths below identify the organised source files; the numbered launchers execute their byte-identical copies in `work/`.

| Manuscript | Source | Output or description |
|---|---|---|
| Table 1 (published work) | Manuscript references | Literature comparison, not generated |
| Table 2 (eye features) | `pipeline/step2_eye_features.py`, `config.py` | Definitions, manually formatted |
| Figure 1 | `figures/fig1_pipeline.py` | Updated method schematic (illustrative; no data required) |
| Table 3 | `pipeline/step5_report.py`, `statistical_analysis/sd_tables.py` | `REPORT.md`, `SD_TABLES.md` |
| Figure 2 | `figures/fig2_per_participant.py` | Participant window accuracy |
| Table 4 | `experiments/exp_supplied_features.py report`, `statistical_analysis/sd_tables.py` | `TABLE3_SUPPLIED_FEATURES.md` |
| Table 5 | `experiments/exp_ablation.py report`, `statistical_analysis/sd_tables.py` | `TABLE4_ABLATION.md` |
| Figure 3, Table 6 | `figures/fig3_confusion_table5.py`, `statistical_analysis/sd_tables.py` | Confusion matrices and per-emotion recall |
| Figure 4 | `figures/fig4_valence_arousal.py` | Illustrative valence/arousal space |
| Figure 5 | `figures/fig5_seen_vs_unseen.py` | Held-out clips comparison |
| Table 7 | `experiments/sensitivity/exp_unseen_norm.py` (original source); `launchers/run_unseen_norm.bat` and `launchers/unseen_norm_report.bat` | 60-clip standardisation sensitivity |
| Table 8 | `experiments/exp_protocols.py report`, `statistical_analysis/sd_tables.py` | `TABLE6_PROTOCOLS.md` |
| Figures 6–8, Table A1 | `statistical_analysis/signatures.py` | Scalp/eye signatures and `SIGNATURES.md` |
| Figures 9 and A1 | `statistical_analysis/intensity.py` | Intensity and within-clip analyses |
| Model tuning | `experiments/exp_tuning.py report` | `TUNING.md` |
| ICA ablation | `launchers/run_no_ica.bat`, `statistical_analysis/ica_recall.py` | `NO_ICA.md`, `ICA_RECALL.md` |
| Feature-group importance | `launchers/run_importance.bat`, `launchers/run_importance_eye.bat` | `IMPORTANCE.md` |
| Classifier comparison | `launchers/run_classifiers.bat` | `CLASSIFIERS.md` |
| Data-size control | `launchers/run_datasize.bat` | `DATASIZE.md` |
| Additional sensitivity checks | `launchers/run_eye_norm.bat`, `launchers/run_eye_nosmooth.bat`, `launchers/run_eyesess_preview.bat`, `launchers/run_seeds.bat`, `experiments/exp_smoothing.py report` | Eye normalisation, smoothing and seed variability |
| Leakage diagnostics | `validation/checks.py`, `validation/label_shuffle_test.py` | Fold checks and chance-level test |

## Protocol and limitations

- `utils/splits.py` defines all folds. In each fold, 16 participants train the preliminary model, 3 validation participants select epochs, and 19 train the final model. The held-out participant is excluded from classifier training and validation. In the unseen-clips protocol, the 20 selected clips are also excluded from classifier training and validation.
- EEG is resampled from 1000 to 500 Hz. ICA is fitted on the 250 Hz branch (1–100 Hz); the analysis branch is 200 Hz (0.1–70 Hz), with ICA applied before feature extraction.
- Raw eye features use group-mean imputation; the official e12–e23 features are zero-filled at import before standardisation. EEG is z-scored per participant/session and eye features per participant. The main pipeline uses each participant's unlabelled data from all clips (including held-out clips); whole-clip LDS smoothing is offline. The sensitivity analysis re-standardises the existing smoothed features from the 60 seen clips; previously mean-filled values are not recomputed. This is not a fully online evaluation.
- The code retains the original eye validity logic; the textual validity fallback depends on the pandas dtype. See `pipeline/step2_eye_features.py`.
- The unseen-clip protocol is a secondary assessment after development on the SEED-VII benchmark, not an untouched external dataset.
- Late fusion is the normalised product of the three model probabilities; no fusion weights are fitted. Fixed seeds are used, but GPU results need not be bit-exact. `validation/checks.py` checks prediction row alignment and flags accuracy deviations exceeding one percentage point. Historic prediction files omit some training-provenance metadata; the checks explicitly report this.
- Statistical analyses use participants as the unit of analysis where specified; paired differences use participant-wise Wilcoxon tests, with Holm correction within planned families and bootstrap confidence intervals where reported.

## Citation and code reuse

Please cite the manuscript and the original SEED-VII dataset publication. The authors will update bibliographic details after publication. Dataset access is separate from source-code access. A source-code licence is pending author/institution approval; no new licence is asserted by this README. Do not infer permission to redistribute the dataset from this repository.

## License
The source code is licensed under the MIT License. The SEED-VII dataset remains subject to its original access and usage conditions.

