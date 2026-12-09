"""Paths and fixed settings. Edit DATA paths below (or set the environment variables) - nothing else in the code is machine-specific."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))

# ---- SEED-VII dataset (obtain from BCMI, SJTU; not redistributed with this code) ----
SEED_ROOT = os.environ.get('SEED_ROOT', r'C:\SEED VII')
RAW_EEG   = os.environ.get('SEED_RAW_EEG',  os.path.join(SEED_ROOT, 'EEG_raw', 'EEG_raw'))            # <subj>_<date>_<session>.cnt
RAW_EYE   = os.environ.get('SEED_RAW_EYE',  os.path.join(SEED_ROOT, 'EYE_raw', 'EYE_raw'))            # <subj>_<date>_<session>.tsv
EEG_FEAT  = os.environ.get('SEED_EEG_FEAT', os.path.join(SEED_ROOT, 'New folder', 'EEG_features', 'EEG_features'))   # official <subj>.mat
EYE_FEAT  = os.environ.get('SEED_EYE_FEAT', os.path.join(SEED_ROOT, 'New folder', 'EYE_features', 'EYE_features'))   # official <subj>.mat
CONT_DIR  = os.environ.get('SEED_CONT',     os.path.join(SEED_ROOT, 'continuous_labels', 'continuous_labels'))     # <subj>.mat
SAVE_INFO = os.environ.get('SEED_SAVE_INFO', os.path.join(SEED_ROOT, 'save_info', 'save_info'))                   # trigger csv files
LOCS      = os.environ.get('SEED_LOCS',     os.path.join(HERE, 'channel_62_pos.locs'))                                  # 62-channel positions (SEED)

# ---- outputs of this pipeline ----
OUT = os.environ.get('SEED7_OUT', os.path.join(HERE, 'outputs'))
CACHE, PRED, RES, LOGS = (os.path.join(OUT, d) for d in ('cache', 'predictions', 'results', 'logs'))
FIGS = os.path.join(OUT, 'figures')
INDEX = os.path.join(CACHE, 'index.npz')          # labels / participant / clip / session / official eye / ratings per window
NO_ICA = os.environ.get('SEED7_NO_ICA', '0') == '1'   # ablation (run_no_ica.bat): EEG features without ICA, kept apart from the main ones
EEG_DIR = os.path.join(CACHE, 'eeg_features_noica' if NO_ICA else 'eeg_features')     # per recording
EYE_DIR = os.path.join(CACHE, 'eye_features')     # per recording
EYERAW = os.path.join(CACHE, 'eyeraw.npz')        # 20 raw eye features aligned with the index rows
XFILE = os.path.join(CACHE, 'X_noica.npy' if NO_ICA else 'X.npy')   # final 652 features (normalised + LDS)
XFILE_NOICA = os.path.join(CACHE, 'X_noica.npy')   # the same, built from EEG without ICA (exp_no_ica.py)

# The 12 window-level eye features supplied with SEED-VII (columns e12-e23 of the supplied 33-feature files) are not named in the files.
# Names inferred from their values: e18 (0.031) and e20 (240) equal the supplied clip-level "saccade duration average" (e30) and
# "saccade amplitude average" (e31); e22/e23 are zero in 37 % / 68 % of the 4-s windows, as expected for blink duration mean / SD at
# 0.33 blinks/s (no blink: ~27 %; fewer than two: ~63 %); e12/e13 (0.28 / 0.17 s) match fixation durations; e14-e17 (28-71 px) are the
# dispersion block. Order = SEED eye-feature list: fixation duration (2), dispersion (4), saccade duration and amplitude (4), blink duration (2).
SUPPLIED_EYE = {12: 'Fixation duration, mean', 13: 'Fixation duration, SD', 14: 'Dispersion X, mean', 15: 'Dispersion Y, mean',
                16: 'Dispersion X, SD', 17: 'Dispersion Y, SD', 18: 'Saccade duration, mean', 19: 'Saccade duration, SD',
                20: 'Saccade amplitude, mean', 21: 'Saccade amplitude, SD', 22: 'Blink duration, mean', 23: 'Blink duration, SD'}
EYE_TYPES = {'pupil': ['pupil_mean', 'pupil_sd', 'pupil_slope', 'pupil_rel', 'pupil_lr_diff'],
             'blinks': ['blink_n', 'blink_dur', 'e22', 'e23'],
             'fixations': ['fix_n', 'fix_dur_mean', 'fix_dur_max', 'fix_spread', 'e12', 'e13', 'e14', 'e15', 'e16', 'e17'],
             'saccades': ['sacc_n', 'sacc_amp', 'e18', 'e19', 'e20', 'e21'],
             'gaze': ['gaze_x', 'gaze_y', 'gaze_dispersion', 'gaze_speed', 'gaze_path'],
             'recording': ['valid_frac', 'eye_dist']}
for d in (CACHE, PRED, RES, LOGS, FIGS, EEG_DIR, EYE_DIR): os.makedirs(d, exist_ok=True)

# ---- fixed experimental settings (as in the paper) ----
EMO = ['Happy', 'Surprise', 'Neutral', 'Sad', 'Disgust', 'Fear', 'Anger']
LABELS_80 = [0, 2, 4, 3, 6, 6, 3, 4, 2, 0, 0, 2, 4, 3, 6, 6, 3, 4, 2, 0,      # emotion of clips 1-80 (SEED-VII stimulus list)
             6, 3, 5, 2, 1, 1, 2, 5, 3, 6, 6, 3, 5, 2, 1, 1, 2, 5, 3, 6,
             0, 1, 4, 5, 6, 6, 5, 4, 1, 0, 0, 1, 4, 5, 6, 6, 5, 4, 1, 0,
             4, 3, 5, 1, 0, 0, 1, 5, 3, 4, 4, 3, 5, 1, 0, 0, 1, 5, 3, 4]
SUBJECTS = list(range(1, 21))
RUN = [int(x) for x in os.environ.get('SEED7_RUN', ','.join(map(str, SUBJECTS))).split(',')]   # test participants to TRAIN in exp_*.py (quick tests)
INPUTS = {'eeg_eye': slice(0, 652), 'eeg': slice(0, 620), 'eye': slice(620, 652)}      # columns of X
# unseen-clip test set: 20 clips (3 per emotion, 2 Neutral), drawn once with numpy default_rng(0), fixed before any training
UNSEEN_CLIPS = {'Happy': [20, 51, 75], 'Surprise': [26, 49, 64], 'Neutral': [2, 24], 'Sad': [4, 39, 72],
                'Disgust': [18, 53, 71], 'Fear': [38, 54, 73], 'Anger': [15, 31, 56]}
# TabM
EPOCHS = int(os.environ.get('SEED7_EPOCHS', 100)); MEMBERS = int(os.environ.get('SEED7_MEMBERS', 32)); DBLOCK = 512
PATIENCE, BATCH, LR, WD, NBINS, DEMB = 15, 64, 2e-3, 3e-4, 48, 16
