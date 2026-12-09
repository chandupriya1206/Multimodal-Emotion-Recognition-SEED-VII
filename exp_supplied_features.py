"""Table 3 (window and clip accuracy) - the same TabM recipe, LOSO folds, validation split and seeds as step4 (loso), on the features SUPPLIED with the dataset:
official DE-LDS (5 bands x 62 = 310) and the official eye features (33), normalised as in step 3 (EEG: z-score per participant x
session; eye: per participant), no other processing. Inputs: all (343, early fusion), eeg (310), eye (33); late fusion of the three.
Usage:  python exp_supplied_features.py            train (resumable; run several copies in parallel)
        python exp_supplied_features.py report     -> results/TABLE3_SUPPLIED_FEATURES.md (needs the step4 loso predictions too)"""
import os, sys, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics, paired, clip_outputs
from splits import fold_rows
D = load_index(); Y, SUB, VID, SES = D['Y'], D['SUB'], D['VID'], D['SES']; N = len(Y); OUTD = exp_dir('supplied')
COLS = {'all': np.arange(343), 'eeg': np.arange(310), 'eye': np.arange(310, 343)}
path = lambda k: os.path.join(OUTD, f'{k[0]}_t{k[1]:02d}.npz')

def supplied_matrix():
    DE = D['de_lds'].astype(np.float64).reshape(N, -1); EYE = np.nan_to_num(D['eye'].astype(np.float64))
    def znorm(A, groups):
        A = A.copy()
        for g in np.unique(groups):
            m = groups == g; mu = np.nanmean(A[m], 0); B = np.where(np.isfinite(A[m]), A[m], mu); A[m] = (B - mu) / (B.std(0) + 1e-6)
        return np.nan_to_num(A)
    return np.hstack([znorm(DE, SUB * 10 + SES), znorm(EYE, SUB)]).astype(np.float32)

if __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    XS = supplied_matrix()
    def work(k):
        inp, t = k; tr, va, src, te = fold_rows(t, 'loso', SUB, VID); X = XS[:, COLS[inp]]
        P, ep = select_and_retrain(X, Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'supplied {inp} participant {t}')
        return dict(P=P, te=te, epochs=ep) | clip_outputs(P, te, Y, VID)
    run_tasks([(i, t) for i in COLS for t in RUN], path, work, 'supplied')
elif __name__ == '__main__':
    acc = {s: {k: [] for k in ['eeg', 'eye', 'early', 'late']} for s in ['sup', 'ours']}; clip = {s: {k: [] for k in acc['sup']} for s in acc}
    for t in SUBJECTS:
        sp = {i: load_pred(path((i, t))) for i in COLS}
        ou = {i: load_pred(os.path.join(PRED, f'loso_{i}_t{t:02d}.npz')) for i in INPUTS}
        for src, o, names in [('sup', sp, ['eeg', 'eye', 'all']), ('ours', ou, ['eeg', 'eye', 'eeg_eye'])]:
            te = o[names[2]][0]
            for k, n in zip(['eeg', 'eye', 'early'], names): m = metrics(o[n][0], o[n][1], Y, VID, SUB); acc[src][k].append(m[0]); clip[src][k].append(m[3])
            m = metrics(te, late(*(o[n][1] for n in names)), Y, VID, SUB); acc[src]['late'].append(m[0]); clip[src]['late'].append(m[3])
    md = ['# Table 3 - supplied features vs our features (same TabM, LOSO, 20 participants; window accuracy)', '',
          '| Input | Supplied features (%) | Our features (%) | Gain (points) [95% bootstrap CI] | Better | Wilcoxon p | Clip accuracy, supplied / ours (%) |', '|---|---|---|---|---|---|---|']
    for k, lab in [('eeg', 'EEG only'), ('eye', 'Eye only'), ('early', 'Early fusion'), ('late', 'Late fusion')]:
        a, b = np.array(acc['ours'][k]), np.array(acc['sup'][k]); g, lo, hi, nb, p = paired(a, b)
        md.append(f'| {lab} | {b.mean():.2f} ± {b.std(ddof=1):.2f} | {a.mean():.2f} ± {a.std(ddof=1):.2f} | {g:+.2f} [{lo:.1f}, {hi:.1f}] | {nb}/20 | {p:.2g} | {np.mean(clip["sup"][k]):.2f} / {np.mean(clip["ours"][k]):.2f} |')
    open(os.path.join(RES, 'TABLE3_SUPPLIED_FEATURES.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
