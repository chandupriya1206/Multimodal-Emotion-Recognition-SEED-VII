"""Automatic checks - run after step 4 (or any time). Exit code 1 if a check FAILS.
  1. index: one emotion per clip, equal to the stimulus list; sessions 1-4; every participant has 80 clips
  2. splits (both protocols, all 20 folds, using the SAME fold code as training, splits.py): test participant never in training /
     validation / retraining; 16 + 3 participants; unseen protocol: the 20 test clips never in training/validation, test = those clips
  3. features: X finite, N x 652 (N = index rows)
  4. predictions: 20 files per set; each scores exactly its fold's test windows; probabilities valid; training-set size and
     validation participants match the fold (SKIP for prediction files that do not store them, e.g. the original runs)
  5. reproduction: results vs the published values (tolerance: GPU training is not bit-exact; +-1.0 point is flagged, not failed)"""
import os, sys, numpy as np
from config import *
from sklearn.metrics import f1_score
PUBLISHED = {('loso', 'eeg_eye'): 70.97, ('loso', 'eeg'): 49.82, ('loso', 'eye'): 65.94, ('loso', 'late'): 74.54,
             ('unseen', 'eeg_eye'): 49.02, ('unseen', 'eeg'): 41.78, ('unseen', 'eye'): 40.19, ('unseen', 'late'): 53.07}
fails, warns = [], []
def check(ok, msg, warn=False):
    print(('PASS ' if ok else ('WARN ' if warn else 'FAIL ')) + msg)
    if not ok: (warns if warn else fails).append(msg)
d = np.load(INDEX); Y = d['y'].astype(int); SUB = d['subj'].astype(int); VID = d['vid'].astype(int); SES = d['session'].astype(int)
check(all(len(np.unique(Y[VID == v])) == 1 and Y[VID == v][0] == LABELS_80[v - 1] for v in range(1, 81)), '1 index: one label per clip = stimulus list')
check(all(np.all(SES[VID == v] == (v - 1) // 20 + 1) for v in range(1, 81)), '1 index: session = clip block')
check(all(len(np.unique(VID[SUB == s])) == 80 for s in SUBJECTS), '1 index: 80 clips per participant')
UN = np.isin(VID, [q for v in UNSEEN_CLIPS.values() for q in v])
check(len(np.unique(VID[UN])) == 20 and all(EMO[Y[VID == q][0]] == e for e, vs in UNSEEN_CLIPS.items() for q in vs), '2 unseen clip set: 20 clips, emotions as listed')
from splits import val_split, fold_rows
ok = True
for proto in ('loso', 'unseen'):
    for t in SUBJECTS:
        try: fold_rows(t, proto, SUB, VID)
        except AssertionError: ok = False; print(f'  fold {t} {proto} violates a split rule')
check(ok, '2 splits: all 20 folds x 2 protocols pass the leakage guards (test participant and, for unseen, test clips never in training/validation)')
if os.path.exists(XFILE):
    X = np.load(XFILE, mmap_mode='r'); check(X.shape == (len(Y), 652) and np.isfinite(X).all(), f'3 features: X {X.shape}, all finite')
else: print('SKIP 3 features: no X.npy (step 3 not run here)')
res = {}; skipped = 0
for proto in ('loso', 'unseen'):
    for inp in INPUTS:
        fs = {t: os.path.join(PRED, f'{proto}_{inp}_t{t:02d}.npz') for t in SUBJECTS}; have = {t: f for t, f in fs.items() if os.path.exists(f)}
        if not have: continue
        check(len(have) == 20, f'4 {proto} {inp}: {len(have)}/20 prediction files' + ('' if len(have) == 20 else ' - INCOMPLETE (see logs/step4_errors.txt)'))
        ok, okp, okv, acc = True, True, True, {}
        for t, f in have.items():
            z = np.load(f); tr, va, src, exp = fold_rows(t, proto, SUB, VID)
            ok &= np.array_equal(np.sort(z['te']), exp); P = z['P']; okp &= P.shape == (len(exp), 7) and np.allclose(P.sum(1), 1, atol=1e-4) and (P >= 0).all()
            if 'val_participants' in z.files and 'n_train' in z.files:
                okv &= sorted(z['val_participants'].tolist()) == sorted(val_split(t)[1]) and int(z['n_train']) == len(src)
            else: skipped += 1
            acc[t] = (P.argmax(1) == Y[z['te']]).mean() * 100
        check(ok, f'4 {proto} {inp}: each file scores exactly its fold\'s test windows')
        check(okp, f'4 {proto} {inp}: probabilities valid')
        if all('n_train' in np.load(f).files for f in have.values()): check(okv, f'4 {proto} {inp}: training-set size and validation participants match the fold')
        else: print(f'SKIP 4 {proto} {inp}: training-set size / validation participants not stored in these prediction files (original runs)')
        res[(proto, inp)] = acc
for proto in ('loso', 'unseen'):
    if all(len(res.get((proto, i), {})) == 20 for i in INPUTS):
        L = {}
        for t in SUBJECTS:
            Z = {i: np.load(os.path.join(PRED, f'{proto}_{i}_t{t:02d}.npz')) for i in INPUTS}; te = np.sort(Z['eeg_eye']['te'])
            lp = sum(np.log(Z[i]['P'][np.argsort(Z[i]['te'])] + 1e-9) for i in INPUTS); L[t] = (lp.argmax(1) == Y[te]).mean() * 100
        res[(proto, 'late')] = L
for k, v in PUBLISHED.items():
    if len(res.get(k, {})) == 20:
        m = np.mean(list(res[k].values())); check(abs(m - v) <= 1.0, f'5 {k[0]} {k[1]}: {m:.2f} % vs published {v:.2f} % (diff {m - v:+.2f})', warn=True)
print(f'\n{len(fails)} FAIL, {len(warns)} WARN'); sys.exit(1 if fails else 0)
