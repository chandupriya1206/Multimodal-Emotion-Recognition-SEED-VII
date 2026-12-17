"""Check for reviewer comment 4: does the per-participant standardisation use information from the unseen test clips?
In the main pipeline (step 3) the mean fill and z-score of each participant (x session for EEG) use ALL 80 clips, including the 20
unseen clips (features only, never labels). Here every participant's statistics come from the 60 SEEN clips only, and are then applied
to all of that participant's windows, so nothing about the unseen clips enters any normalisation. Everything else is unchanged
(same model, folds, validation split, seeds; protocol 'unseen').
Implementation: X.npy is already z-scored and LDS-smoothed; z-scoring and the LDS are both linear per column, so re-standardising X with
the mean/SD of the seen-clip rows of each group (participant x session for EEG, participant for eye) equals standardising with seen-clip
statistics (to within the LDS's small change of the SD).
Usage (from C:\\SEED VII\\SEED7_public):
  python extras\\exp_unseen_norm.py build    make cache/X_seennorm.npy (once, before the workers)
  python extras\\exp_unseen_norm.py          train (resumable; run 2 copies in parallel)  ~60 trainings
  python extras\\exp_unseen_norm.py report   -> outputs/results/UNSEEN_NORM.md"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics, paired
from splits import fold_rows, UNSEEN_IDS
D = load_index(); Y, SUB, VID, SES = D['Y'], D['SUB'], D['VID'], D['SES']; OUTD = exp_dir('unseen_norm')
XS = os.path.join(CACHE, 'X_seennorm.npy'); path = lambda k: os.path.join(OUTD, f'{k[0]}_t{k[1]:02d}.npz')
UN = np.isin(VID, UNSEEN_IDS)

def build():
    X = np.load(XFILE).astype(np.float64); isEEG = np.arange(652) < 620
    for s in SUBJECTS:
        groups = [((SUB == s) & (SES == g), isEEG) for g in np.unique(SES[SUB == s])] + [(SUB == s, ~isEEG)]
        for m, cols in groups:
            ref = m & ~UN; mu = X[np.ix_(ref, cols)].mean(0); sd = X[np.ix_(ref, cols)].std(0)
            X[np.ix_(m, cols)] = (X[np.ix_(m, cols)] - mu) / (sd + 1e-6)
    np.save(XS, X.astype(np.float32)); print('saved', XS)

if __name__ == '__main__' and 'build' in sys.argv:
    build()
elif __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    if not os.path.exists(XS): build()
    X = np.load(XS)
    def work(k):
        inp, t = k; tr, va, src, te = fold_rows(t, 'unseen', SUB, VID); Xc = X[:, INPUTS[inp]]
        P, ep = select_and_retrain(Xc, Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'seen-clip norm {inp} participant {t}')
        return dict(P=P, te=te, epochs=ep)
    run_tasks([(i, t) for i in INPUTS for t in RUN], path, work, 'unseen-norm')
elif __name__ == '__main__':
    md = ['# Unseen clips: normalisation from all clips (main) vs from seen clips only (20 participants, window acc. %)', '',
          '| Model | Main (all clips) | Seen clips only | Difference | Better with seen-only | Wilcoxon p | Clip acc. main / seen-only |', '|---|---|---|---|---|---|---|']
    for lab, ins in [('Late fusion', list(INPUTS)), ('Early fusion', ['eeg_eye']), ('Eye only', ['eye']), ('EEG only', ['eeg'])]:
        A, B, CA, CB = [], [], [], []
        for t in SUBJECTS:
            La = [load_pred(os.path.join(PRED, f'unseen_{i}_t{t:02d}.npz')) for i in ins]; Lb = [load_pred(path((i, t))) for i in ins]
            assert np.array_equal(La[0][0], Lb[0][0])
            ma = metrics(La[0][0], late(*(x[1] for x in La)) if len(ins) > 1 else La[0][1], Y, VID, SUB)
            mb = metrics(Lb[0][0], late(*(x[1] for x in Lb)) if len(ins) > 1 else Lb[0][1], Y, VID, SUB)
            A.append(ma[0]); B.append(mb[0]); CA.append(ma[3]); CB.append(mb[3])
        A, B = np.array(A), np.array(B); g, lo, hi, nb, p = paired(B, A)
        md.append(f'| {lab} | {A.mean():.2f} ± {A.std(ddof=1):.2f} | {B.mean():.2f} ± {B.std(ddof=1):.2f} | {g:+.2f} [{lo:+.1f}, {hi:+.1f}] | {nb}/20 | {p:.2g} | {np.mean(CA):.2f} / {np.mean(CB):.2f} |')
    open(os.path.join(RES, 'UNSEEN_NORM.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
