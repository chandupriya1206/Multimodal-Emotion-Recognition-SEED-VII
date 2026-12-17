"""Table 6 - the same 652 features, TabM recipe and late fusion under the evaluation protocols of published SEED-VII studies, so that each
published result has a matching number from this pipeline. Fixed settings; the epoch count is chosen on a validation part of the TRAINING
data only and the test part is predicted once. (LOSO and unseen clips are step4's 'loso' and 'unseen'.)
  sd4      per participant, 4-fold CV by clip position (clips 1-5 / 6-10 / 11-15 / 16-20 of every session; 60 training, 20 test clips)
  pool4    one pooled model, the same 4 clip folds, all participants together
  t10_5_5  clips 1-10 training / 11-15 validation / 16-20 test of every session, all participants pooled, no retraining
  p25      train on 5 random participants (25 %), test on the other 15; 6 random splits
  rnd5     random 5-fold CV over the 1,600 participant-clip pairs, pooled
  xsess    per participant, train on 3 sessions, test on the 4th (cross-session)
  win811   random 8:1:1 split of WINDOWS, pooled, no retraining (shows the effect of a window-level split)
  losoS    LOSO within each session
In folds with retraining, validation = the next fold (sd4, pool4, rnd5, xsess) or, for losoS, the same 3 participants as step 4.
Usage:  python exp_protocols.py [protocols]   train (resumable; several copies may run in parallel), e.g. python exp_protocols.py sd4,xsess
        python exp_protocols.py report        -> results/TABLE6_PROTOCOLS.md"""
import os, sys, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics
from splits import val_split
D = load_index(); Y, SUB, VID, SES = D['Y'], D['SUB'], D['VID'], D['SES']; N = len(Y); OUTD = exp_dir('protocols')
POS = (VID - 1) % 20 + 1; FOLD = (POS - 1) // 5 + 1; PAIR = SUB * 100 + VID; W = lambda m: np.where(m)[0]
_up = np.unique(PAIR); _r = np.random.default_rng(0).permutation(len(_up)); _m = dict(zip(_up[_r], np.arange(len(_up)) % 5)); RF = np.array([_m[p] for p in PAIR])
_wr = np.random.default_rng(0).random(N); WSPL = np.where(_wr < .8, 0, np.where(_wr < .9, 1, 2))
ORDER = ['sd4', 'pool4', 't10_5_5', 'p25', 'rnd5', 'xsess', 'win811', 'losoS']
SPLITS = {'sd4': [(s, k) for s in SUBJECTS for k in range(1, 5)], 'pool4': [(k, 0) for k in range(1, 5)], 't10_5_5': [(0, 0)],
          'p25': [(r, 0) for r in range(6)], 'rnd5': [(k, 0) for k in range(5)], 'xsess': [(s, g) for s in SUBJECTS for g in range(1, 5)],
          'win811': [(0, 0)], 'losoS': [(t, g) for t in SUBJECTS for g in range(1, 5)]}
def split(proto, a, b):
    """-> (train, validation, test, retrain?) row indices for split (a, b) of a protocol."""
    if proto == 'sd4': m = SUB == a; return W(m & ~np.isin(FOLD, [b, b % 4 + 1])), W(m & (FOLD == b % 4 + 1)), W(m & (FOLD == b)), True
    if proto == 'pool4': return W(~np.isin(FOLD, [a, a % 4 + 1])), W(FOLD == a % 4 + 1), W(FOLD == a), True
    if proto == 't10_5_5': return W(POS <= 10), W((POS > 10) & (POS <= 15)), W(POS > 15), False
    if proto == 'p25':
        p = np.random.default_rng(a).permutation(np.arange(1, 21)); trs = p[:5]
        return W(np.isin(SUB, trs[:4])), W(SUB == trs[4]), W(~np.isin(SUB, trs)), True
    if proto == 'rnd5': return W(~np.isin(RF, [a, (a + 1) % 5])), W(RF == (a + 1) % 5), W(RF == a), True
    if proto == 'xsess': m = SUB == a; return W(m & ~np.isin(SES, [b, b % 4 + 1])), W(m & (SES == b % 4 + 1)), W(m & (SES == b)), True
    if proto == 'win811': return W(WSPL == 0), W(WSPL == 1), W(WSPL == 2), False
    if proto == 'losoS': trs, vas = val_split(a); m = SES == b; return W(m & np.isin(SUB, trs)), W(m & np.isin(SUB, vas)), W(m & (SUB == a)), True
path = lambda k: os.path.join(OUTD, f'{k[0]}_{k[1]:02d}_{k[2]}_{k[3]}.npz')

if __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import tabm_fit, tabm_pred
    X = np.load(XFILE); sel = sys.argv[1].split(',') if len(sys.argv) > 1 else ORDER
    def work(k):
        p, a, b, inp = k; tr, va, te, retrain = split(p, a, b); Xc = X[:, INPUTS[inp]]; seed = 1000 * ORDER.index(p) + 10 * a + b
        assert not set(tr) & set(te) and not set(va) & set(te), 'train/validation overlap the test set'
        if p in ('p25', 'losoS'): assert not np.isin(SUB[te], SUB[np.r_[tr, va]]).any(), 'a test participant in training'
        if p in ('sd4', 'pool4', 't10_5_5', 'rnd5', 'xsess'): assert not np.isin(PAIR[te], PAIR[np.r_[tr, va]]).any(), 'a clip of a participant in both training and test'
        st = f'{p} {a}/{b} {inp}'; m, ep = tabm_fit(Xc[tr], Y[tr], EPOCHS, 100 + seed, (Xc[va], Y[va], SUB[va]), stage=st + ' step 1')
        if retrain: src = np.r_[tr, va]; m, _ = tabm_fit(Xc[src], Y[src], ep, 200 + seed, stage=st + f' step 2 ({ep} ep)')
        return dict(P=tabm_pred(m, Xc[te]), te=te, epochs=ep, n_train=len(tr) + (len(va) if retrain else 0))
    run_tasks([(p, a, b, i) for p in sel for (a, b) in SPLITS[p] for i in INPUTS], path, work, 'protocols')
elif __name__ == '__main__':
    NAME = {'sd4': 'Per-participant 4-fold CV by clip', 'pool4': 'Pooled 4-fold CV', 't10_5_5': 'Trials 10/5/5 (balanced accuracy)',
            'p25': 'Training on 25% of participants', 'rnd5': 'Random 5-fold, participant-clip pairs', 'xsess': 'Cross-session',
            'win811': 'Random split of windows', 'losoS': 'LOSO within session'}
    md = ['# Table 6 - same pipeline under published protocols (auto-generated)', '',
          'Mean over participants (over splits for p25) of window accuracy (%); for trials 10/5/5: balanced accuracy (mean recall), as published.', '',
          '| Protocol | EEG | Eye | Late fusion | Early fusion |', '|---|---|---|---|---|']
    for p in ORDER:
        if not all(os.path.exists(path((p, a, b, i))) for a, b in SPLITS[p] for i in INPUTS): md.append(f'| {NAME[p]} | (not complete) | | | |'); continue
        row = {}
        for inp in list(INPUTS) + ['late']:
            G = []
            for a, b in SPLITS[p]:
                if inp == 'late':
                    L = [load_pred(path((p, a, b, i))) for i in INPUTS]; G.append((a, L[0][0], late(*(x[1] for x in L))))
                else: te, P = load_pred(path((p, a, b, inp))); G.append((a, te, P))
            te = np.concatenate([g[1] for g in G]); P = np.concatenate([g[2] for g in G])
            if p == 'p25': V = np.array([metrics(t_, P_, Y, VID, SUB) for _, t_, P_ in G])
            else: V = np.array([metrics(te[SUB[te] == s], P[SUB[te] == s], Y, VID, SUB) for s in np.unique(SUB[te])])
            row[inp] = V.mean(0)
        j = 2 if p == 't10_5_5' else 0
        md.append(f"| {NAME[p]} | {row['eeg'][j]:.2f} | {row['eye'][j]:.2f} | {row['late'][j]:.2f} | {row['eeg_eye'][j]:.2f} |")
    open(os.path.join(RES, 'TABLE6_PROTOCOLS.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
