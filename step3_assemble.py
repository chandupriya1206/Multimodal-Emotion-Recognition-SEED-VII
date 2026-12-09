"""Step 3 - one feature matrix X (N windows x 652), label-free:
  columns 0-619   EEG: 10 measures x 62 channels (measure-major), from step 1
  columns 620-651 eye: 20 raw eye features (step 2) + official SEED-VII eye features e12-e23 (fixation/saccade block;
                  the official pupil block is not used because its light-reflex removal was fitted on all participants)
Alignment: the first min(len) windows of each clip are matched to the index rows; missing values -> mean of the same
normalisation group (official eye features: already 0 from step 0). Normalisation: z-score per participant x session (EEG) and per participant (eye). No clipping.
Smoothing: whole-clip LDS (Kalman filter + RTS smoother, A = 1, Q = 0.001, R = 1, P0 = 0.1, initial state = clip mean) - OFFLINE:
each window uses all windows of its own clip (no labels, no other clips).
-> cache/X.npy, cache/X_names.json, results/STEP3_ASSEMBLY.md (with SEED7_NO_ICA=1: cache/X_noica.npy, results/STEP3_ASSEMBLY_NOICA.md)"""
import os, glob, json, numpy as np
from config import *
CH = [l.split()[-1] for l in open(LOCS) if l.strip()]
MEAS = [f'DE_{b}' for b in ['delta', 'theta', 'alpha', 'beta', 'gamma']] + ['relpow_theta', 'relpow_alpha', 'permutation_entropy', 'higuchi_fd', 'periodic_alpha']
import sys
if os.path.exists(XFILE) and '--force' not in sys.argv: print(f'step 3: {XFILE} exists - skipped (use --force to rebuild)'); raise SystemExit(0)
d = np.load(INDEX); SUB, VID, SES = d['subj'].astype(int), d['vid'].astype(int), d['session'].astype(int); N = len(SUB)
files = sorted(glob.glob(os.path.join(EEG_DIR, '*.npz')))
files = [f for f in files if not f.endswith('.tmp.npz')]
if len(files) < 80: raise SystemExit(f'ERROR: only {len(files)}/80 recordings in {EEG_DIR} - run step 1 first')
if not os.path.exists(EYERAW): raise SystemExit('ERROR: run step 2 first')
arr = {m: np.full((N, 62), np.nan, np.float32) for m in MEAS}; mism = []
for fn in files:
    s = int(os.path.basename(fn).split('_')[0]); z = np.load(fn)
    for k in z.files:
        m, vid = k.rsplit('|', 1); rows = np.where((SUB == s) & (VID == int(vid)))[0]; a = z[k]; T = min(len(a), len(rows))
        arr[m][rows[:T]] = a[:T]
        if m == MEAS[0] and len(a) != len(rows): mism.append((s, int(vid), len(a), len(rows)))
EEG = np.concatenate([arr[m] for m in MEAS], 1)
names = [f'{m}|{c}' for m in MEAS for c in CH]
EYEN = ['pupil_mean', 'pupil_sd', 'pupil_slope', 'pupil_rel', 'pupil_lr_diff', 'valid_frac', 'blink_n', 'blink_dur', 'gaze_x', 'gaze_y',
        'gaze_dispersion', 'gaze_speed', 'gaze_path', 'fix_n', 'fix_dur_mean', 'fix_dur_max', 'sacc_n', 'sacc_amp', 'fix_spread', 'eye_dist']
EYE = np.hstack([np.load(EYERAW)['eyeraw'].astype(np.float32), d['eye'][:, 12:24].astype(np.float32)])
names += [f'eyeraw|{n}' for n in EYEN] + [f'eye_official|e{i:02d}' for i in range(12, 24)]
X = np.hstack([EEG, EYE]); isEEG = np.r_[np.ones(EEG.shape[1], bool), np.zeros(EYE.shape[1], bool)]
assert X.shape[1] == 652, X.shape
nan_frac = np.isnan(X).mean(0)
for s in SUBJECTS:          # NaN -> mean of the same normalisation group, then z-score
    groups = [((SUB == s) & (SES == g), isEEG) for g in np.unique(SES[SUB == s])] + [((SUB == s), ~isEEG)]
    for m, cols in groups:
        A = X[np.ix_(m, cols)]; mu = np.nanmean(A, 0); A = np.where(np.isfinite(A), A, mu)
        X[np.ix_(m, cols)] = (A - mu) / (A.std(0) + 1e-6)
X = np.nan_to_num(X)
first = np.r_[True, (SUB[1:] != SUB[:-1]) | (VID[1:] != VID[:-1])]; VST = np.where(first)[0]; VEN = np.r_[VST[1:], N]
for a, b in zip(VST, VEN):       # whole-clip LDS
    x = X[a:b].astype(np.float64); T = len(x); m = np.zeros_like(x); P = np.zeros(T); mp, Pp = x.mean(0), .1
    for t in range(T):
        if t > 0: mp, Pp = m[t - 1], P[t - 1] + .001
        K = Pp / (Pp + 1.); m[t] = mp + K * (x[t] - mp); P[t] = (1 - K) * Pp
    s_ = m.copy()
    for t in range(T - 2, -1, -1): J = P[t] / (P[t] + .001); s_[t] = m[t] + J * (s_[t + 1] - m[t])
    X[a:b] = s_
np.save(XFILE, X.astype(np.float32)); json.dump(names, open(XFILE[:-4] + '_names.json', 'w'))
metas = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(EEG_DIR, '*.json')))]
ne = np.array([m['n_excluded'] for m in metas]); ni = np.array([m['n_ic'] for m in metas])
md = ['# Step 3 - assembly summary (auto-generated)', '',
      f'- Recordings: {len(metas)}; windows: {N}; features: 652 (620 EEG + 32 eye).',
      f'- ICs per recording: mean {ni.mean():.1f} (min {ni.min()}, max {ni.max()}); eye ICs removed (P(eye) > 0.5): mean {ne.mean():.2f}, max {ne.max()}.',
      f'- Clips whose EEG window count differs from the index rows: {len(mism)} of {len(VST)} '
      f'(trimmed to the shorter; missing rows filled with the group mean). Largest differences: {sorted(mism, key=lambda r: -abs(r[2] - r[3]))[:5]} (participant, clip, EEG windows, index rows).',
      f"- Recordings whose event count is not 40 or whose first sample is not 0 (check them): {[m['file'] for m in metas if m.get('n_events', 40) != 40 or m.get('first_samp', 0) != 0] or 'none'}.",
      f'- Missing values before filling: max {nan_frac.max()*100:.2f} % of windows in any column (eye columns: windows without usable eye data).']
open(os.path.join(RES, 'STEP3_ASSEMBLY_NOICA.md' if NO_ICA else 'STEP3_ASSEMBLY.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
