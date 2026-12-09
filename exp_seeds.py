"""Run-to-run variability (Section 3.1): the main LOSO models (EEG, eye, early fusion) are retrained with two further pairs of random
seeds (selection 1100 + t / 2100 + t, final model 1200 + t / 2200 + t instead of 100 + t / 200 + t); features, folds, validation
participants, epoch selection and fusion are identical to step 4. Seed set 0 = the main run (predictions/loso_*).
Usage:  python exp_seeds.py check     exit code 1 if X.npy or the main LOSO predictions are missing
        python exp_seeds.py           train (resumable; run several copies in parallel)
        python exp_seeds.py report    -> results/SEEDS.md"""
import os, sys, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics, paired, clip_outputs
from splits import fold_rows
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; OUTD = exp_dir('seeds'); SEEDSETS = (1, 2)
path = lambda k: os.path.join(OUTD, f's{k[0]}_{k[1]}_t{k[2]:02d}.npz')
ref = lambda i, t: os.path.join(PRED, f'loso_{i}_t{t:02d}.npz')

if __name__ == '__main__' and 'check' in sys.argv:
    V29X = os.path.join(os.environ.get('ORIG_ROOT', SEED_ROOT), 'seed_embc_v29', 'cache', 'X_v29.npy')
    if not os.path.exists(XFILE) and os.path.exists(V29X):
        import shutil; shutil.copy(V29X, XFILE); shutil.copy(XFILE_NOICA[:-4] + '_names.json', XFILE[:-4] + '_names.json'); print(f'copied {V29X} -> {XFILE}')
    if not os.path.exists(XFILE): print(f'ERROR: {XFILE} missing - run run_all.bat (steps 0-3) first'); sys.exit(1)
    miss = [ref(i, t) for i in INPUTS for t in SUBJECTS if not os.path.exists(ref(i, t))]
    print(f'main LOSO predictions: {60 - len(miss)}/60 present'); sys.exit(1 if miss else 0)
elif __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    X = np.load(XFILE); assert X.shape == (len(Y), 652), X.shape
    def work(k):
        s, inp, t = k; tr, va, src, te = fold_rows(t, 'loso', SUB, VID)
        P, ep = select_and_retrain(np.ascontiguousarray(X[:, INPUTS[inp]]), Y, SUB, tr, va, src, te, 1000 * s + 100 + t, 1000 * s + 200 + t,
                                   EPOCHS, stage=f'seed set {s} {inp} participant {t}')
        return dict(P=P, te=te, epochs=ep) | clip_outputs(P, te, Y, VID)
    order = ['eeg_eye', 'eeg', 'eye']                                  # slowest first
    run_tasks([(s, i, t) for s in SEEDSETS for i in order for t in RUN], path, work, 'seeds')
elif __name__ == '__main__':
    K = ('eeg', 'eye', 'early', 'late'); R = {s: {k: [] for k in K} for s in (0,) + SEEDSETS}
    for t in SUBJECTS:
        for s in R:
            o = {i: load_pred(ref(i, t) if s == 0 else path((s, i, t))) for i in INPUTS}; te = o['eye'][0]
            for i in INPUTS: assert np.array_equal(o[i][0], te)
            m = lambda P: metrics(te, P, Y, VID, SUB)
            R[s]['eeg'].append(m(o['eeg'][1])); R[s]['eye'].append(m(o['eye'][1])); R[s]['early'].append(m(o['eeg_eye'][1]))
            R[s]['late'].append(m(late(o['eeg'][1], o['eye'][1], o['eeg_eye'][1])))
    R = {s: {k: np.array(v) for k, v in d.items()} for s, d in R.items()}       # (20, 4): window acc, macro-F1, balanced acc, clip acc
    lab = {'eeg': 'EEG only', 'eye': 'Eye only', 'early': 'Early fusion', 'late': 'Late fusion'}
    md = ['# Run-to-run variability: three seed sets (LOSO, 20 participants; window accuracy, mean over participants)', '',
          'Seed set 0 = main run. Range = largest minus smallest of the three means; per-participant SD = SD over the three runs, averaged',
          'over participants.', '',
          '| Model | Seed set 0 (%) | Seed set 1 (%) | Seed set 2 (%) | Mean of 3 (%) | Range (points) | Per-participant SD (points) | Macro-F1, mean of 3 |',
          '|---|---|---|---|---|---|---|---|']
    for k in K:
        a = np.stack([R[s][k][:, 0] for s in R]); mu = a.mean(1)
        md.append(f'| {lab[k]} | ' + ' | '.join(f'{v:.2f}' for v in mu) + f' | {mu.mean():.2f} | {mu.max() - mu.min():.2f} | {a.std(0, ddof=1).mean():.2f} | '
                  f'{np.mean([R[s][k][:, 1].mean() for s in R]):.2f} |')
    md += ['', 'Main comparisons in each seed set (points; 95 % bootstrap CI; participants better; Wilcoxon p):', '']
    for s in R:
        a = paired(R[s]['late'][:, 0], R[s]['early'][:, 0]); b = paired(R[s]['eye'][:, 0], R[s]['eeg'][:, 0])
        md.append(f'- Seed set {s}: late vs early fusion {a[0]:+.2f} [{a[1]:.1f}, {a[2]:.1f}], {a[3]}/20, p = {a[4]:.2g}; '
                  f'eye vs EEG {b[0]:+.2f} [{b[1]:.1f}, {b[2]:.1f}], {b[3]}/20, p = {b[4]:.2g}.')
    open(os.path.join(RES, 'SEEDS.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
