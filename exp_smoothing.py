"""Section 3.2, smoothing order and scope. Rebuilds the 652 features from the step 1/2 outputs in two other ways and trains the same
models (LOSO, step4 recipe, seeds and folds):
  paper  : missing values filled -> LDS on the raw features (all 652) -> z-score   (order of the official SEED-VII code)
  noeye  : missing values filled -> LDS on the raw EEG features only (eye features not smoothed) -> z-score
  nolds  : missing values filled -> z-score, no smoothing (Section 3.9; early fusion only)
  causal : running (causal) z-score + forward-only Kalman filter: every window uses only itself and earlier windows (Section 3.9).
           Running z-score: mean and SD of the same group up to and including the window, in viewing order; missing values -> that
           running mean; the first window of a group gets 0; values clipped to +-6. Forward LDS starts at the clip's first window.
The main pipeline (step 3) is: fill -> z-score -> LDS on all 652; the build checks that it reproduces X.npy before going on.
Normalisation groups and the LDS (A = C = 1, Q = 0.001, R = 1, P0 = 0.1, start = clip mean) are as in step 3.
Usage:  python exp_smoothing.py            build the two matrices (once) and train (resumable; several copies may run in parallel)
        python exp_smoothing.py report     -> results/SMOOTHING.md (needs the step4 loso predictions too)"""
import os, sys, glob, json, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics, paired, clip_outputs
from splits import fold_rows
D = load_index(); Y, SUB, VID, SES = D['Y'], D['SUB'], D['VID'], D['SES']; N = len(Y); OUTD = exp_dir('smoothing')
XP, XE = os.path.join(CACHE, 'X_smooth_paper.npy'), os.path.join(CACHE, 'X_smooth_noeye.npy')
XN, XC = os.path.join(CACHE, 'X_smooth_none.npy'), os.path.join(CACHE, 'X_smooth_causal.npy')
JOBS = {'paper_eeg_eye': (XP, INPUTS['eeg_eye']), 'paper_eeg': (XP, INPUTS['eeg']), 'paper_eye': (XP, INPUTS['eye']),
        'noeye_eeg_eye': (XE, INPUTS['eeg_eye']), 'noeye_eye': (XE, INPUTS['eye']),          # EEG-only model of 'noeye' = paper_eeg
        'nolds_eeg_eye': (XN, INPUTS['eeg_eye']),
        'causal_eeg_eye': (XC, INPUTS['eeg_eye']), 'causal_eeg': (XC, INPUTS['eeg']), 'causal_eye': (XC, INPUTS['eye'])}
path = lambda k: os.path.join(OUTD, f'{k[0]}_t{k[1]:02d}.npz')

def build():
    MEAS = [f'DE_{b}' for b in ['delta', 'theta', 'alpha', 'beta', 'gamma']] + ['relpow_theta', 'relpow_alpha', 'permutation_entropy', 'higuchi_fd', 'periodic_alpha']
    arr = {m: np.full((N, 62), np.nan, np.float32) for m in MEAS}
    for fn in [f for f in sorted(glob.glob(os.path.join(EEG_DIR, '*.npz'))) if not f.endswith('.tmp.npz')]:     # alignment as step 3
        s = int(os.path.basename(fn).split('_')[0]); z = np.load(fn)
        for k in z.files:
            m, vid = k.rsplit('|', 1); rows = np.where((SUB == s) & (VID == int(vid)))[0]; a = z[k]; T = min(len(a), len(rows)); arr[m][rows[:T]] = a[:T]
    EYE = np.hstack([np.load(EYERAW)['eyeraw'].astype(np.float32), D['eye'][:, 12:24].astype(np.float32)])
    RAW = np.hstack([np.concatenate([arr[m] for m in MEAS], 1), EYE]).astype(np.float64); isEEG = np.r_[np.ones(620, bool), np.zeros(32, bool)]
    GROUPS = [(((SUB == s) & (SES == g)), isEEG) for s in SUBJECTS for g in np.unique(SES[SUB == s])] + [((SUB == s), ~isEEG) for s in SUBJECTS]
    def fill(X):
        X = X.copy()
        for m, c in GROUPS: A = X[np.ix_(m, c)]; mu = np.nanmean(A, 0); X[np.ix_(m, c)] = np.where(np.isfinite(A), A, mu)
        return np.nan_to_num(X)
    def zscore(X):
        X = X.copy()
        for m, c in GROUPS: A = X[np.ix_(m, c)]; X[np.ix_(m, c)] = (A - A.mean(0)) / (A.std(0) + 1e-6)
        return np.nan_to_num(X)
    first = np.r_[True, (SUB[1:] != SUB[:-1]) | (VID[1:] != VID[:-1])]; VST = np.where(first)[0]; VEN = np.r_[VST[1:], N]
    def lds(X, cols):
        X = X.copy()
        for a, b in zip(VST, VEN):
            x = X[a:b][:, cols]; T = len(x); m = np.zeros_like(x); P = np.zeros(T); mp, Pp = x.mean(0), .1
            for t in range(T):
                if t > 0: mp, Pp = m[t - 1], P[t - 1] + .001
                K = Pp / (Pp + 1.); m[t] = mp + K * (x[t] - mp); P[t] = (1 - K) * Pp
            s_ = m.copy()
            for t in range(T - 2, -1, -1): J = P[t] / (P[t] + .001); s_[t] = m[t] + J * (s_[t + 1] - m[t])
            X[a:b, cols] = s_
        return X
    F = fill(RAW); err = np.abs(lds(zscore(F), np.arange(652)) - np.load(XFILE)).max()
    print(f'check: main order rebuilt vs X.npy, max abs difference {err:.2e}')
    if err > 1e-3: raise SystemExit('ERROR: could not reproduce X.npy - stop')
    np.save(XP, zscore(lds(F, np.arange(652))).astype(np.float32)); np.save(XE, zscore(lds(F, np.arange(620))).astype(np.float32))
    np.save(XN, zscore(F).astype(np.float32))
    assert np.all(np.diff(SUB * 1000 + VID) >= 0), 'rows must be in participant / clip (viewing) order'
    def causal_z(A):
        ok = np.isfinite(A); n = np.cumsum(ok, 0); s1 = np.cumsum(np.where(ok, A, 0), 0); s2 = np.cumsum(np.where(ok, A * A, 0), 0)
        mu = s1 / np.maximum(n, 1); sd = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mu ** 2, 0))
        Z = (np.where(ok, A, mu) - mu) / (sd + 1e-6); Z[n < 2] = 0.
        return np.clip(Z, -6, 6)
    Z = np.zeros_like(RAW)
    for m, c in GROUPS: r = np.where(m)[0]; cc = np.where(c)[0]; Z[np.ix_(r, cc)] = causal_z(RAW[np.ix_(r, cc)])
    Z = np.nan_to_num(Z); C = np.empty_like(Z)
    for a, b in zip(VST, VEN):                     # forward-only Kalman filter
        x = Z[a:b]; m = np.empty_like(x); mp, Pp = x[0].copy(), .1
        for t in range(len(x)):
            if t > 0: mp, Pp = m[t - 1], P + .001
            K = Pp / (Pp + 1.); m[t] = mp + K * (x[t] - mp); P = (1 - K) * Pp
        C[a:b] = m
    np.save(XC, C.astype(np.float32))

if __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    if not all(os.path.exists(f) for f in (XP, XE, XN, XC)): build()
    MAT = {f: np.load(f) for f in (XP, XE, XN, XC)}
    def work(k):
        job, t = k; f, c = JOBS[job]; tr, va, src, te = fold_rows(t, 'loso', SUB, VID)
        P, ep = select_and_retrain(MAT[f][:, c], Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'smoothing {job} participant {t}')
        return dict(P=P, te=te, epochs=ep) | clip_outputs(P, te, Y, VID)
    run_tasks([(j, t) for j in JOBS for t in RUN], path, work, 'smoothing')
elif __name__ == '__main__':
    def get(name, t):
        if name.startswith('main_'): return load_pred(os.path.join(PRED, f'loso_{name[5:]}_t{t:02d}.npz'))
        return load_pred(path((name, t)))
    sets = {'main': ['main_eeg_eye', 'main_eeg', 'main_eye'], 'paper': ['paper_eeg_eye', 'paper_eeg', 'paper_eye'], 'noeye': ['noeye_eeg_eye', 'paper_eeg', 'noeye_eye']}
    A = {}
    for s, (ea, ee, ey) in sets.items():
        A[s] = {k: [] for k in ['late', 'early', 'eeg', 'eye']}
        for t in SUBJECTS:
            o = {k: get(n, t) for k, n in zip(['early', 'eeg', 'eye'], [ea, ee, ey])}
            for k in o: A[s][k].append(metrics(*o[k], Y, VID, SUB)[0])
            A[s]['late'].append(metrics(o['early'][0], late(*(o[k][1] for k in o)), Y, VID, SUB)[0])
    md = ['# Smoothing order and scope (LOSO, window accuracy, 20 participants)', '', '| Model | Main (z-score, then LDS) | LDS, then z-score | p | Eye not smoothed | p |', '|---|---|---|---|---|---|']
    for k in ['late', 'early', 'eeg', 'eye']:
        m = np.array(A['main'][k]); a = np.array(A['paper'][k]); b = np.array(A['noeye'][k])
        md.append(f'| {k} | {m.mean():.2f} | {a.mean():.2f} | {paired(a, m)[4]:.2g} | {b.mean():.2f} | {paired(b, m)[4]:.2g} |')
    nl = np.array([metrics(*get('nolds_eeg_eye', t), Y, VID, SUB) for t in SUBJECTS]); mn = np.array([metrics(*get('main_eeg_eye', t), Y, VID, SUB) for t in SUBJECTS])
    md += ['', f'No smoothing (early fusion): window {nl[:, 0].mean():.2f} %, clip {nl[:, 3].mean():.2f} % '
           f'(vs main {mn[:, 0].mean():.2f} / {mn[:, 3].mean():.2f}; lower for {(nl[:, 0] < mn[:, 0]).sum()}/20, p = {paired(nl[:, 0], mn[:, 0])[4]:.2g})']
    cz = []
    for t in SUBJECTS:
        o = [get(f'causal_{i}', t) for i in INPUTS]; cz.append(metrics(o[0][0], late(*(x[1] for x in o)), Y, VID, SUB))
    cz = np.array(cz); md.append(f'Causal processing (late fusion): window {cz[:, 0].mean():.2f} %, clip {cz[:, 3].mean():.2f} %')
    open(os.path.join(RES, 'SMOOTHING.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
