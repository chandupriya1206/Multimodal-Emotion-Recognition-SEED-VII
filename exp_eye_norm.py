"""Check of the normalisation choice for the eye features (Section 2.4): the eye model is retrained with the 32 eye features z-scored
per participant x SESSION (as the EEG) instead of per participant; everything else (missing-value filling, whole-clip LDS, TabM recipe,
LOSO folds, validation participants, seeds) is identical to step 3 / step 4. Late fusion = main EEG model x new eye model x main
early-fusion model. Also reports how much of each feature's variance is a session offset (after removing emotion means).
Usage:  python exp_eye_norm.py check     exit code 1 if inputs or the main LOSO predictions are missing
        python exp_eye_norm.py           train (resumable; run several copies in parallel)
        python exp_eye_norm.py report    -> results/EYE_NORM.md"""
import os, sys, json, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics, paired, holm, clip_outputs
from splits import fold_rows
D = load_index(); Y, SUB, VID, SES = D['Y'], D['SUB'], D['VID'], D['SES']; OUTD = exp_dir('eye_norm')
path = lambda k: os.path.join(OUTD, f'eye_t{k:02d}.npz')
ref = lambda i, t: os.path.join(PRED, f'loso_{i}_t{t:02d}.npz')
XEYE = os.path.join(CACHE, 'X_eye_session.npy')

def raw_eye():
    return np.hstack([np.load(EYERAW)['eyeraw'].astype(np.float64), D['eye'][:, 12:24].astype(np.float64)])
def norm_lds(E, by_session):
    E = E.copy()
    for s in SUBJECTS:
        groups = [(SUB == s) & (SES == g) for g in np.unique(SES[SUB == s])] if by_session else [SUB == s]
        for m in groups:
            A = E[m]; mu = np.nanmean(A, 0); A = np.where(np.isfinite(A), A, mu); E[m] = (A - mu) / (A.std(0) + 1e-6)
    E = np.nan_to_num(E); N = len(E)
    first = np.r_[True, (SUB[1:] != SUB[:-1]) | (VID[1:] != VID[:-1])]; VST = np.where(first)[0]; VEN = np.r_[VST[1:], N]
    for a, b in zip(VST, VEN):          # whole-clip LDS, as step 3
        x = E[a:b]; T = len(x); m = np.zeros_like(x); P = np.zeros(T); mp, Pp = x.mean(0), .1
        for t in range(T):
            if t > 0: mp, Pp = m[t - 1], P[t - 1] + .001
            K = Pp / (Pp + 1.); m[t] = mp + K * (x[t] - mp); P[t] = (1 - K) * Pp
        s_ = m.copy()
        for t in range(T - 2, -1, -1): J = P[t] / (P[t] + .001); s_[t] = m[t] + J * (s_[t + 1] - m[t])
        E[a:b] = s_
    return E

if __name__ == '__main__' and 'check' in sys.argv:
    V29X = os.path.join(os.environ.get('ORIG_ROOT', SEED_ROOT), 'seed_embc_v29', 'cache', 'X_v29.npy')
    if not os.path.exists(XFILE) and os.path.exists(V29X):
        import shutil; shutil.copy(V29X, XFILE); shutil.copy(XFILE_NOICA[:-4] + '_names.json', XFILE[:-4] + '_names.json'); print(f'copied {V29X} -> {XFILE}')
    for f in (XFILE, EYERAW, INDEX):
        if not os.path.exists(f): print(f'ERROR: {f} missing - run run_all.bat (steps 0-3) first'); sys.exit(1)
    if not os.path.exists(XEYE):
        E0 = raw_eye(); Xm = np.load(XFILE, mmap_mode='r')
        d = np.abs(norm_lds(E0, False) - np.asarray(Xm[:, 620:652], np.float64)).max()
        print(f'per-participant eye features rebuilt here vs {os.path.basename(XFILE)}: max |difference| = {d:.2e} (must be ~0)')
        if d > 1e-3: print('ERROR: the rebuild does not reproduce the main eye features'); sys.exit(1)
        np.save(XEYE, norm_lds(E0, True).astype(np.float32)); print(f'saved {XEYE}')
    miss = [ref(i, t) for i in INPUTS for t in SUBJECTS if not os.path.exists(ref(i, t))]
    print(f'main LOSO predictions: {60 - len(miss)}/60 present'); sys.exit(1 if miss else 0)
elif __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    X = np.ascontiguousarray(np.load(XEYE)); assert X.shape == (len(Y), 32), X.shape
    def work(t):
        tr, va, src, te = fold_rows(t, 'loso', SUB, VID)
        P, ep = select_and_retrain(X, Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'eye (session z-score) participant {t}')
        return dict(P=P, te=te, epochs=ep) | clip_outputs(P, te, Y, VID)
    run_tasks(list(RUN), path, work, 'eye-norm')
elif __name__ == '__main__':
    R = {k: {s: [] for s in ('part', 'sess')} for k in ('eye', 'late')}
    for t in SUBJECTS:
        o = {i: load_pred(ref(i, t)) for i in INPUTS}; n = load_pred(path(t)); assert np.array_equal(n[0], o['eye'][0])
        te = o['eye'][0]; m = lambda P: metrics(te, P, Y, VID, SUB)
        R['eye']['part'].append(m(o['eye'][1])); R['eye']['sess'].append(m(n[1]))
        R['late']['part'].append(m(late(o['eeg'][1], o['eye'][1], o['eeg_eye'][1]))); R['late']['sess'].append(m(late(o['eeg'][1], n[1], o['eeg_eye'][1])))
    R = {k: {s: np.array(v) for s, v in d.items()} for k, d in R.items()}
    st = {k: paired(R[k]['part'][:, 0], R[k]['sess'][:, 0]) for k in R}; hp = holm([st[k][4] for k in R])
    md = ['# Eye features: normalisation per participant (main) vs per participant x session (LOSO, 20 participants)', '',
          'Difference = per participant minus per session (window accuracy, points), 95 % bootstrap CI; better = participants with higher',
          'accuracy with per-participant normalisation; Wilcoxon, Holm over the two rows. Late fusion uses the main EEG and early-fusion models.', '',
          '| Model | Per participant (%) | Per participant x session (%) | Difference [95% CI] | Better per participant | Holm p | Clip acc. per participant / per session |',
          '|---|---|---|---|---|---|---|']
    for j, (k, lab) in enumerate([('eye', 'Eye only (32)'), ('late', 'Late fusion')]):
        a, b = R[k]['part'], R[k]['sess']; g, lo, hi, nb, _ = st[k]
        md.append(f'| {lab} | {a[:, 0].mean():.2f} ± {a[:, 0].std(ddof=1):.2f} | {b[:, 0].mean():.2f} ± {b[:, 0].std(ddof=1):.2f} | {g:+.2f} [{lo:.1f}, {hi:.1f}] | {nb}/20 | {hp[j]:.2g} | {a[:, 3].mean():.1f} / {b[:, 3].mean():.1f} |')
    # session offsets before normalisation: share of within-participant variance explained by session after removing emotion means
    def share(A):
        out = []
        for j in range(A.shape[1]):
            r = []
            for s in SUBJECTS:
                m = SUB == s; x = A[m, j]; ok = np.isfinite(x); x, y, se = x[ok], Y[m][ok], SES[m][ok]
                if x.std() == 0: continue
                res = x.copy()
                for k in np.unique(y): res[y == k] -= res[y == k].mean()
                r.append(np.array([res[se == q].mean() for q in se]).var() / x.var())
            out.append(np.mean(r))
        return np.array(out)
    se_eye = share(raw_eye()); se_de = share(D['de_lds'].reshape(len(Y), -1).astype(np.float64))
    NM = json.load(open(XFILE[:-4] + '_names.json'))[620:652]
    md += ['', '## Session offsets before normalisation (share of within-participant variance explained by session, emotion means removed)', '',
           f'- EEG (DE supplied with the dataset, 310 features): median {np.median(se_de)*100:.1f} %, largest {se_de.max()*100:.1f} %.',
           f'- Eye (32 features): median {np.median(se_eye)*100:.1f} %, largest {se_eye.max()*100:.1f} % ({NM[int(se_eye.argmax())]}); '
           f'features above 10 %: ' + (', '.join(NM[i].split('|')[1] for i in np.where(se_eye > .1)[0]) or 'none') + '.',
           '- Emotions per session (each session contains five of the seven): ' +
           '; '.join(f'session {g}: {sorted(set(Y[(SES == g)].tolist()))}' for g in np.unique(SES)) + ' (labels 0-6).']
    open(os.path.join(RES, 'EYE_NORM.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
