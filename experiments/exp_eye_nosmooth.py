"""Does smoothing make the eye features clip-specific? (Sections 3.2 / 4.3). The eye-only model is trained on the 32 eye features
WITHOUT the whole-clip LDS (same filling and per-participant z-score as step 3), under both protocols (LOSO and unseen clips; step 4
recipe, folds, validation participants and seeds), and the drop from seen to unseen clips is compared with that of the smoothed
(main) eye model. The drop is measured on the same 20 held-out clips: LOSO predictions restricted to those clips vs unseen-clip
predictions.
Usage:  python exp_eye_nosmooth.py check     exit code 1 if inputs or the main predictions are missing
        python exp_eye_nosmooth.py           train (resumable; run several copies in parallel)
        python exp_eye_nosmooth.py report    -> results/EYE_NOSMOOTH.md"""
import os, sys, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, metrics, paired, holm, clip_outputs
from splits import fold_rows, UNSEEN_IDS
from exp_eye_norm import raw_eye, norm_lds
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; OUTD = exp_dir('eye_nosmooth'); UN = np.isin(VID, UNSEEN_IDS)
path = lambda k: os.path.join(OUTD, f'{k[0]}_eye_t{k[1]:02d}.npz')
ref = lambda p, i, t: os.path.join(PRED, f'{p}_{i}_t{t:02d}.npz')
XNS = os.path.join(CACHE, 'X_eye_nosmooth.npy')

def norm_only(E):                       # step 3 filling + per-participant z-score, no LDS
    E = E.copy()
    for s in SUBJECTS:
        m = SUB == s; A = E[m]; mu = np.nanmean(A, 0); A = np.where(np.isfinite(A), A, mu); E[m] = (A - mu) / (A.std(0) + 1e-6)
    return np.nan_to_num(E)

if __name__ == '__main__' and 'check' in sys.argv:
    for f in (XFILE, EYERAW, INDEX):
        if not os.path.exists(f): print(f'ERROR: {f} missing'); sys.exit(1)
    if not os.path.exists(XNS):
        E0 = raw_eye(); Xm = np.load(XFILE, mmap_mode='r')
        d = np.abs(norm_lds(E0, False) - np.asarray(Xm[:, 620:652], np.float64)).max()
        print(f'check: smoothed eye features rebuilt vs {os.path.basename(XFILE)}: max |difference| = {d:.2e} (must be ~0)')
        if d > 1e-3: print('ERROR: rebuild does not reproduce the main eye features'); sys.exit(1)
        np.save(XNS, norm_only(E0).astype(np.float32)); print(f'saved {XNS}')
    miss = [ref(p, i, t) for p in ('loso', 'unseen') for i in ('eye', 'eeg') for t in SUBJECTS if not os.path.exists(ref(p, i, t))]
    print(f'main predictions: {80 - len(miss)}/80 present'); sys.exit(1 if miss else 0)
elif __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    X = np.ascontiguousarray(np.load(XNS)); assert X.shape == (len(Y), 32)
    def work(k):
        proto, t = k; tr, va, src, te = fold_rows(t, proto, SUB, VID)
        P, ep = select_and_retrain(X, Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'eye not smoothed {proto} participant {t}')
        return dict(P=P, te=te, epochs=ep) | clip_outputs(P, te, Y, VID)
    run_tasks([(p, t) for p in ('loso', 'unseen') for t in RUN], path, work, 'eye-nosmooth')
elif __name__ == '__main__':
    R = {k: {c: [] for c in ('loso_all', 'loso_20', 'unseen')} for k in ('eeg', 'eye', 'eye_ns')}
    for t in SUBJECTS:
        src = {'eeg': (ref('loso', 'eeg', t), ref('unseen', 'eeg', t)), 'eye': (ref('loso', 'eye', t), ref('unseen', 'eye', t)),
               'eye_ns': (path(('loso', t)), path(('unseen', t)))}
        for k, (fl, fu) in src.items():
            te, P = load_pred(fl); m = UN[te]; R[k]['loso_all'].append(metrics(te, P, Y, VID, SUB)[0]); R[k]['loso_20'].append(metrics(te[m], P[m], Y, VID, SUB)[0])
            R[k]['unseen'].append(metrics(*load_pred(fu), Y, VID, SUB)[0])
    R = {k: {c: np.array(v) for c, v in d.items()} for k, d in R.items()}
    drop = {k: R[k]['loso_20'] - R[k]['unseen'] for k in R}
    lab = {'eeg': 'EEG (smoothed, main)', 'eye': 'Eye, smoothed (main)', 'eye_ns': 'Eye, not smoothed'}
    md = ['# Eye features with and without whole-clip smoothing: seen vs unseen clips (20 participants; window accuracy)', '',
          'Seen = LOSO predictions on the 20 held-out clips (the clips were in training through the other participants); unseen = the',
          'unseen-clip protocol on the same 20 clips. Drop = seen minus unseen (points).', '',
          '| Model | LOSO, all 80 clips (%) | Seen, 20 clips (%) | Unseen, same 20 clips (%) | Drop (points) |', '|---|---|---|---|---|']
    for k in R:
        md.append(f'| {lab[k]} | {R[k]["loso_all"].mean():.2f} | {R[k]["loso_20"].mean():.2f} | {R[k]["unseen"].mean():.2f} | {drop[k].mean():.2f} |')
    a = paired(drop['eye'], drop['eye_ns']); b = paired(R['eye']['unseen'], R['eye_ns']['unseen'])
    md += ['', f'- Drop with smoothing minus drop without: {a[0]:+.2f} points [95% CI {a[1]:.1f}, {a[2]:.1f}], larger with smoothing for {a[3]}/20, Wilcoxon p = {a[4]:.2g}.',
           f'- Unseen clips, smoothed minus not smoothed: {b[0]:+.2f} points [95% CI {b[1]:.1f}, {b[2]:.1f}], better with smoothing for {b[3]}/20, Wilcoxon p = {b[4]:.2g}.']
    open(os.path.join(RES, 'EYE_NOSMOOTH.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
