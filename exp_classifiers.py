"""Classifier comparison (Section 3.2): other classifiers on the SAME 652 features (cache/X.npy), LOSO folds, validation participants and
selection rule as TabM (step 4). For every fold: one setting is chosen on the 3 validation participants (mean per-participant macro-F1),
then the model is refitted on all 19 participants and the test participant is predicted once. Class weights N / (7 n_c) everywhere.
  logreg  multinomial logistic regression; C chosen from {0.01, 0.1, 1}
  gbdt    gradient-boosted trees (scikit-learn HistGradientBoosting, 31 leaves, lr 0.1); number of trees chosen in steps of 25 (<= 500)
  mlp     plain MLP: TabM's 3 x 512 blocks and training recipe, ONE member, NO feature embeddings; epochs chosen as for TabM
  mlp_ple the same MLP WITH TabM's piecewise-linear embeddings (= TabM with k = 1)
  TabM    (k = 32, embeddings) = the main run, predictions/loso_*.npz
Each model is trained on EEG (620), eye (32) and EEG + eye (652); late fusion as in the paper.
Usage:  python exp_classifiers.py check     exit code 1 if the main LOSO predictions are missing
        python exp_classifiers.py           train (resumable; run several copies in parallel)
        python exp_classifiers.py report    -> results/CLASSIFIERS.md"""
import os, sys, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics, paired, holm, clip_outputs
from splits import fold_rows
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; OUTD = exp_dir('classifiers')
MODELS = ['mlp', 'mlp_ple', 'logreg', 'gbdt']; COLS = {'eeg': np.arange(620), 'eye': np.arange(620, 652), 'eeg_eye': np.arange(652)}
path = lambda k: os.path.join(OUTD, f'{k[0]}_{k[1]}_t{k[2]:02d}.npz')
ref = lambda i, t: os.path.join(PRED, f'loso_{i}_t{t:02d}.npz')

def cw(y):
    n = np.bincount(y, minlength=7).astype(float); return (len(y) / (7 * np.maximum(n, 1)))[y]
def fit_logreg(X, tr, va, src, te, t):
    from sklearn.linear_model import LogisticRegression
    from tabm_core import macro_f1_people
    mk = lambda C: LogisticRegression(C=C, max_iter=3000, tol=1e-4)
    sc = {}
    for C in (0.01, 0.1, 1.0):
        m = mk(C).fit(X[tr], Y[tr], sample_weight=cw(Y[tr])); sc[C] = macro_f1_people(Y[va], m.predict(X[va]), SUB[va])
    C = max(sc, key=sc.get); m = mk(C).fit(X[src], Y[src], sample_weight=cw(Y[src])); return m.predict_proba(X[te]), C
def fit_gbdt(X, tr, va, src, te, t):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from tabm_core import macro_f1_people
    mk = lambda n, s: HGB(max_iter=n, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=s)
    m = mk(500, 100 + t).fit(X[tr], Y[tr], sample_weight=cw(Y[tr])); best, bn = -1, 25
    for n, P in enumerate(m.staged_predict_proba(X[va]), 1):
        if n % 25 == 0:
            s_ = macro_f1_people(Y[va], P.argmax(1), SUB[va])
            if s_ > best: best, bn = s_, n
    m = mk(bn, 200 + t).fit(X[src], Y[src], sample_weight=cw(Y[src])); return m.predict_proba(X[te]), bn

if __name__ == '__main__' and 'check' in sys.argv:
    V29X = os.path.join(os.environ.get('ORIG_ROOT', SEED_ROOT), 'seed_embc_v29', 'cache', 'X_v29.npy')
    if not os.path.exists(XFILE) and os.path.exists(V29X):          # authors' PC: use the paper's feature matrix (same columns, see NO_ICA.md check)
        import shutil; shutil.copy(V29X, XFILE); shutil.copy(XFILE_NOICA[:-4] + '_names.json', XFILE[:-4] + '_names.json'); print(f'copied {V29X} -> {XFILE}')
    if not os.path.exists(XFILE): print(f'ERROR: {XFILE} missing - run run_all.bat (steps 0-3) first'); sys.exit(1)
    miss = [ref(i, t) for i in INPUTS for t in SUBJECTS if not os.path.exists(ref(i, t))]
    print(f'main LOSO predictions: {60 - len(miss)}/60 present'); sys.exit(1 if miss else 0)
elif __name__ == '__main__' and 'report' not in sys.argv:
    X = np.load(XFILE); assert X.shape == (len(Y), 652), X.shape
    def work(k):
        mod, inp, t = k; tr, va, src, te = fold_rows(t, 'loso', SUB, VID); Xc = np.ascontiguousarray(X[:, COLS[inp]])
        if mod in ('mlp', 'mlp_ple'):
            from tabm_core import select_and_retrain
            hp = dict(plain=True) if mod == 'mlp' else dict(k=1)
            P, sel = select_and_retrain(Xc, Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'{mod} {inp} participant {t}', **hp)
        else: P, sel = (fit_logreg if mod == 'logreg' else fit_gbdt)(Xc, tr, va, src, te, t)
        return dict(P=P, te=te, selected=sel) | clip_outputs(P, te, Y, VID)
    run_tasks([(m, i, t) for m in MODELS for i in COLS for t in RUN], path, work, 'classifiers')
elif __name__ == '__main__':
    LAB = {'logreg': 'Logistic regression', 'gbdt': 'Gradient-boosted trees', 'mlp': 'MLP (1 member, no embeddings)',
           'mlp_ple': 'MLP + piecewise-linear embeddings (TabM, k = 1)', 'tabm': 'TabM (k = 32, embeddings; main model)'}
    R = {m: {k: [] for k in ('eeg', 'eye', 'early', 'late')} for m in LAB}; SEL = {m: [] for m in MODELS}
    for t in SUBJECTS:
        for m in LAB:
            if m == 'tabm': o = {i: load_pred(ref(i, t)) for i in INPUTS}
            else:
                o = {i: load_pred(path((m, i, t))) for i in COLS}
                SEL[m].append(float(np.load(path((m, 'eeg_eye', t)))['selected']))
            te = o['eye'][0]
            for i in INPUTS: assert np.array_equal(o[i][0], te)
            mt = lambda P: metrics(te, P, Y, VID, SUB)
            R[m]['eeg'].append(mt(o['eeg'][1])); R[m]['eye'].append(mt(o['eye'][1])); R[m]['early'].append(mt(o['eeg_eye'][1]))
            R[m]['late'].append(mt(late(o['eeg'][1], o['eye'][1], o['eeg_eye'][1])))
    R = {m: {k: np.array(v) for k, v in d.items()} for m, d in R.items()}       # (20, 4): window acc, macro-F1, balanced acc, clip acc
    md = ['# Classifier comparison (LOSO, 20 participants; same 652 features, folds, validation participants and fusion)', '',
          'Window accuracy, mean ± SD over participants (%). Selection on the validation participants: C (logistic regression), number of',
          'trees (boosting), number of epochs (MLPs, TabM).', '',
          '| Classifier | EEG (620) | Eye (32) | Early fusion (652) | Late fusion | Late fusion: macro-F1 | Late fusion: clip acc. |', '|---|---|---|---|---|---|---|']
    for m, lab in LAB.items():
        r = R[m]; f = lambda k: f'{r[k][:, 0].mean():.2f} ± {r[k][:, 0].std(ddof=1):.2f}'
        md.append(f'| {lab} | {f("eeg")} | {f("eye")} | {f("early")} | {f("late")} | {r["late"][:, 1].mean():.1f} | {r["late"][:, 3].mean():.1f} |')
    md += ['', 'TabM late fusion against each classifier (window accuracy, points; 95 % bootstrap CI; participants better with TabM; Wilcoxon, Holm over 4):', '',
           '| Compared with | TabM gain, late fusion [95% CI] | Better with TabM | Holm p | TabM gain, early fusion [95% CI] | Holm p |', '|---|---|---|---|---|---|']
    st = {k: [paired(R['tabm'][k][:, 0], R[m][k][:, 0]) for m in MODELS] for k in ('late', 'early')}
    hl, he = holm([s[4] for s in st['late']]), holm([s[4] for s in st['early']])
    for j, m in enumerate(MODELS):
        a, b = st['late'][j], st['early'][j]
        md.append(f'| {LAB[m]} | {a[0]:+.2f} [{a[1]:.1f}, {a[2]:.1f}] | {a[3]}/20 | {hl[j]:.2g} | {b[0]:+.2f} [{b[1]:.1f}, {b[2]:.1f}] | {he[j]:.2g} |')
    md += ['', 'Settings chosen on the validation participants (early-fusion models, median over folds): ' +
           ', '.join(f'{m} {np.median(SEL[m]):g}' for m in MODELS) + ' (C, trees or epochs).']
    open(os.path.join(RES, 'CLASSIFIERS.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
