"""Section 3.2, sensitivity to model settings - nested hyperparameter search on the 652 features (early fusion), LOSO.
In every fold each setting of GRID is trained on the 16 training participants and scored on the 3 validation participants (macro-F1,
early stopping as in step 4); the setting with the best validation score (ties -> the fixed setting) is retrained on all 19 participants
for its selected number of epochs and the test participant is predicted once. The test participant never influences the choice.
Usage:  python exp_tuning.py            train (resumable; run several copies in parallel)
        python exp_tuning.py report     -> results/TUNING.md (compares with step4 loso eeg_eye)"""
import os, sys, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, metrics, paired, clip_outputs
from splits import fold_rows
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; OUTD = exp_dir('tuning')
GRID = {'w512_d01_lr2': dict(d_block=512, dropout=.1, lr=2e-3), 'w256_d01_lr2': dict(d_block=256, dropout=.1, lr=2e-3),
        'w1024_d01_lr2': dict(d_block=1024, dropout=.1, lr=2e-3), 'w512_d03_lr2': dict(d_block=512, dropout=.3, lr=2e-3),
        'w512_d01_lr1': dict(d_block=512, dropout=.1, lr=1e-3)}
FIXED = 'w512_d01_lr2'
path = lambda k: os.path.join(OUTD, f'{k[0]}_t{k[1]:02d}.npz')

if __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import tabm_fit, tabm_pred
    X = np.load(XFILE)
    def val_work(k):
        g, t = k; tr, va, _, _ = fold_rows(t, 'loso', SUB, VID); g = g[4:]
        m, ep = tabm_fit(X[tr], Y[tr], EPOCHS, 100 + t, (X[va], Y[va], SUB[va]), stage=f'tuning {g} participant {t} step 1', **GRID[g])
        return dict(epochs=ep, val_f1=m.val_score)
    run_tasks([('val_' + g, t) for t in RUN for g in GRID], path, val_work, 'tuning (validation)')
    def final_work(k):
        _, t = k; V = {g: np.load(path(('val_' + g, t))) for g in GRID}
        g = max(GRID, key=lambda q: (float(V[q]['val_f1']), q == FIXED)); _, _, src, te = fold_rows(t, 'loso', SUB, VID); ep = int(V[g]['epochs'])
        m, _ = tabm_fit(X[src], Y[src], ep, 200 + t, stage=f'tuning chosen {g} participant {t} step 2 ({ep} ep)', **GRID[g]); P = tabm_pred(m, X[te])
        return dict(P=P, te=te, epochs=ep, chosen=np.array(g), val_scores=np.array([float(V[q]['val_f1']) for q in GRID]), grid=np.array(list(GRID))) | clip_outputs(P, te, Y, VID)
    ready = [('final', t) for t in RUN if all(os.path.exists(path(('val_' + g, t))) for g in GRID)]
    run_tasks(ready, path, final_work, 'tuning (final)')
elif __name__ == '__main__':
    a = np.array([metrics(*load_pred(path(('final', t))), Y, VID, SUB)[0] for t in SUBJECTS])
    b = np.array([metrics(*load_pred(os.path.join(PRED, f'loso_eeg_eye_t{t:02d}.npz')), Y, VID, SUB)[0] for t in SUBJECTS])
    ch = [str(np.load(path(('final', t)))['chosen']) for t in SUBJECTS]; g, lo, hi, nb, p = paired(a, b)
    md = ['# Nested hyperparameter search (early fusion, 652 features, LOSO)', '',
          f'- Tuned: {a.mean():.2f} ± {a.std(ddof=1):.2f} % ; fixed settings: {b.mean():.2f} ± {b.std(ddof=1):.2f} %',
          f'- Difference {g:+.2f} points [95% bootstrap CI {lo:+.1f}, {hi:+.1f}], tuned better for {nb}/20, Wilcoxon p = {p:.2g}',
          f'- Settings chosen: ' + ', '.join(f'{q} x{ch.count(q)}' for q in GRID if ch.count(q))]
    open(os.path.join(RES, 'TUNING.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
