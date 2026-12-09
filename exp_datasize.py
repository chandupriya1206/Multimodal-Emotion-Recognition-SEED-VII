"""Control for the unseen-clip drop (Section 3.5): how much of it comes from training on 60 instead of 80 clips?
The unseen-clip models (trained on the 60 clips outside config.UNSEEN_CLIPS; same folds, validation participants, seeds and recipe as
step 4 'unseen') are retrained and now predict ALL 80 clips of the test participant:
  - the 60 clips that were in training (through the other participants): compared with the main LOSO model (80 training clips) on the
    SAME 60 clips -> effect of the smaller training set alone, with the test clips seen in both cases;
  - the 20 held-out clips: reproduces the unseen-clip result (sanity check against predictions/unseen_*).
Usage:  python exp_datasize.py check     exit code 1 if the main LOSO / unseen predictions are missing
        python exp_datasize.py           train (resumable; run several copies in parallel)
        python exp_datasize.py report    -> results/DATASIZE.md"""
import os, sys, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics, paired, holm, clip_outputs
from splits import fold_rows, UNSEEN_IDS
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; OUTD = exp_dir('datasize')
UN = np.isin(VID, UNSEEN_IDS); COLS = {i: np.arange(652)[INPUTS[i]] for i in INPUTS}
path = lambda k: os.path.join(OUTD, f'{k[0]}_t{k[1]:02d}.npz')
ref = lambda p, i, t: os.path.join(PRED, f'{p}_{i}_t{t:02d}.npz')

if __name__ == '__main__' and 'check' in sys.argv:
    V29X = os.path.join(os.environ.get('ORIG_ROOT', SEED_ROOT), 'seed_embc_v29', 'cache', 'X_v29.npy')
    if not os.path.exists(XFILE) and os.path.exists(V29X):
        import shutil; shutil.copy(V29X, XFILE); shutil.copy(XFILE_NOICA[:-4] + '_names.json', XFILE[:-4] + '_names.json'); print(f'copied {V29X} -> {XFILE}')
    if not os.path.exists(XFILE): print(f'ERROR: {XFILE} missing - run run_all.bat (steps 0-3) first'); sys.exit(1)
    miss = [ref(p, i, t) for p in ('loso', 'unseen') for i in INPUTS for t in SUBJECTS if not os.path.exists(ref(p, i, t))]
    print(f'main LOSO + unseen predictions: {120 - len(miss)}/120 present'); sys.exit(1 if miss else 0)
elif __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    X = np.load(XFILE); assert X.shape == (len(Y), 652), X.shape
    def work(k):
        inp, t = k; tr, va, src, te20 = fold_rows(t, 'unseen', SUB, VID); te = np.where(SUB == t)[0]          # all 80 clips of the test participant
        assert not UN[np.r_[tr, va, src]].any() and set(te20) <= set(te)
        P, ep = select_and_retrain(np.ascontiguousarray(X[:, COLS[inp]]), Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'datasize {inp} participant {t}')
        return dict(P=P, te=te, epochs=ep) | clip_outputs(P, te, Y, VID)
    run_tasks([(i, t) for i in INPUTS for t in RUN], path, work, 'datasize')
elif __name__ == '__main__':
    R = {s: {k: [] for k in ('eeg', 'eye', 'early', 'late')} for s in ('A80_seen60', 'B60_seen60', 'A80_test20', 'B60_test20', 'orig_test20')}
    for t in SUBJECTS:
        A = {i: load_pred(ref('loso', i, t)) for i in INPUTS}; B = {i: load_pred(path((i, t))) for i in INPUTS}; O = {i: load_pred(ref('unseen', i, t)) for i in INPUTS}
        for i in INPUTS: assert np.array_equal(A[i][0], B[i][0]), 'the retrained model must predict the same rows as the LOSO model'
        rows = A['eye'][0]; seen = ~UN[rows]
        for s, src, msk in [('A80_seen60', A, seen), ('B60_seen60', B, seen), ('A80_test20', A, ~seen), ('B60_test20', B, ~seen)]:
            te = rows[msk]; P = {i: src[i][1][msk] for i in INPUTS}; m = lambda Q: metrics(te, Q, Y, VID, SUB)[0]
            R[s]['eeg'].append(m(P['eeg'])); R[s]['eye'].append(m(P['eye'])); R[s]['early'].append(m(P['eeg_eye'])); R[s]['late'].append(m(late(P['eeg'], P['eye'], P['eeg_eye'])))
        te = O['eye'][0]; m = lambda Q: metrics(te, Q, Y, VID, SUB)[0]
        R['orig_test20']['eeg'].append(m(O['eeg'][1])); R['orig_test20']['eye'].append(m(O['eye'][1])); R['orig_test20']['early'].append(m(O['eeg_eye'][1]))
        R['orig_test20']['late'].append(m(late(O['eeg'][1], O['eye'][1], O['eeg_eye'][1])))
    R = {s: {k: np.array(v) for k, v in d.items()} for s, d in R.items()}
    lab = [('eeg', 'EEG only'), ('eye', 'Eye only'), ('early', 'Early fusion'), ('late', 'Late fusion')]
    st = {k: paired(R['A80_seen60'][k], R['B60_seen60'][k]) for k, _ in lab}; hp = holm([st[k][4] for k, _ in lab])
    md = ['# Control: smaller training set (60 instead of 80 clips) on clips seen in training (LOSO, 20 participants; window accuracy)', '',
          '| Input | 80 training clips, 60 seen clips (%) | 60 training clips, same 60 clips (%) | Effect of the smaller training set [95% CI] | Participants lower | Holm p |',
          '|---|---|---|---|---|---|']
    for j, (k, l) in enumerate(lab):
        g, lo, hi, nb, _ = st[k]
        md.append(f'| {l} | {R["A80_seen60"][k].mean():.2f} | {R["B60_seen60"][k].mean():.2f} | {-g:+.2f} [{-hi:.1f}, {-lo:.1f}] | {nb}/20 | {hp[j]:.2g} |')
    md += ['', '## Decomposition of the drop on the 20 held-out clips (late fusion)', '',
           f'- Seen in training (80 clips): {R["A80_test20"]["late"].mean():.2f} %; unseen (60 clips, this run): {R["B60_test20"]["late"].mean():.2f} %; '
           f'total drop {R["A80_test20"]["late"].mean() - R["B60_test20"]["late"].mean():.2f} points.',
           f'- Part attributable to the smaller training set (measured on the 60 seen clips): {R["A80_seen60"]["late"].mean() - R["B60_seen60"]["late"].mean():.2f} points.',
           '', '## Sanity check: the retrained unseen-clip models against the original unseen-clip run (20 held-out clips)', '',
           '| Input | Original run (%) | This run (%) | Mean |difference| per participant (points) |', '|---|---|---|---|']
    for k, l in lab:
        a, b = R['orig_test20'][k], R['B60_test20'][k]; md.append(f'| {l} | {a.mean():.2f} | {b.mean():.2f} | {np.abs(a - b).mean():.2f} |')
    open(os.path.join(RES, 'DATASIZE.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
