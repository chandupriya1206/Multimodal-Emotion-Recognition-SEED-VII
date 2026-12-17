"""Leakage check: label-permutation test on the final 652 features (X.npy) with the same LOSO folds (train on 19, test on 1).
A fast linear classifier (LDA, shrinkage) replaces TabM: the question is whether the PIPELINE carries information about the test labels.
  A. real labels                                  -> clearly above chance (balanced accuracy 14.3 %)
  B. window labels shuffled within each participant -> must be ~ chance; above chance = leakage
  C. each clip given a random emotion (the same for all participants), scored on the TRUE labels -> must be ~ chance
B and C are repeated with 5 permutations.  -> results/LABEL_SHUFFLE_TEST.md"""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from ana_common import *
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; X = np.load(XFILE).astype(np.float32)
def loso(ytrain):
    acc, bal = [], []
    for s in SUBJECTS:
        tr, te = SUB != s, SUB == s; assert not (SUB[tr] == s).any()
        p = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(X[tr], ytrain[tr]).predict(X[te])
        acc.append((p == Y[te]).mean() * 100); bal.append(balanced_accuracy_score(Y[te], p) * 100)
    return np.mean(acc), np.mean(bal), np.std(bal, ddof=1)
rows = [('A. real labels',) + loso(Y)]
for r in range(5):
    rng = np.random.default_rng(r); yb = Y.copy()
    for s in SUBJECTS: m = SUB == s; yb[m] = rng.permutation(Y[m])
    rows.append((f'B. window labels shuffled, run {r + 1}',) + loso(yb))
    vids = np.unique(VID); perm = dict(zip(vids, rng.permutation([Y[VID == q][0] for q in vids]))); rows.append((f'C. clip labels permuted, run {r + 1}',) + loso(np.array([perm[q] for q in VID])))
    print(rows[-2:], flush=True)
write('LABEL_SHUFFLE_TEST.md', ['# Label-shuffle test (LOSO, LDA on the 652 features)', '', 'Chance: balanced accuracy 14.3 %.', '',
      '| Condition | Accuracy (%) | Balanced accuracy (%) | SD over participants |', '|---|---|---|---|'] + [f'| {n} | {a:.2f} | {b:.2f} | {sd:.2f} |' for n, a, b, sd in rows])
