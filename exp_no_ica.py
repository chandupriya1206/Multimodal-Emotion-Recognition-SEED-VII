"""Ablation: the same pipeline without ICA cleaning (Section 3.2). Only the ICA step of step 1 is left out (SEED7_NO_ICA=1); filters,
resampling, common average reference, the 10 EEG measures, eye features, normalisation, LDS, TabM recipe, LOSO folds, validation split
and seeds are identical. The eye features do not depend on ICA, so the eye-only model is not retrained: late fusion without ICA =
EEG model (no ICA) x eye model (main run) x early-fusion model (no ICA).
Usage:  python exp_no_ica.py check     exit code 1 if the main LOSO predictions (step 4, or imported originals) are missing
        python exp_no_ica.py           train EEG (620) and early fusion (652) on cache/X_noica.npy (resumable; run several copies)
        python exp_no_ica.py report    -> results/NO_ICA.md"""
import os, sys, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, late, metrics, paired, holm, clip_outputs
from splits import fold_rows
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; OUTD = exp_dir('no_ica')
COLS = {'eeg': np.arange(620), 'eeg_eye': np.arange(652)}
path = lambda k: os.path.join(OUTD, f'{k[0]}_t{k[1]:02d}.npz')
ref = lambda i, t: os.path.join(PRED, f'loso_{i}_t{t:02d}.npz')

if __name__ == '__main__' and 'check' in sys.argv:
    miss = [ref(i, t) for i in INPUTS for t in SUBJECTS if not os.path.exists(ref(i, t))]
    print(f'main LOSO predictions: {60 - len(miss)}/60 present'); sys.exit(1 if miss else 0)
elif __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    if not os.path.exists(XFILE_NOICA): raise SystemExit(f'ERROR: {XFILE_NOICA} missing - run step 1 and step 3 with SEED7_NO_ICA=1 first')
    X = np.load(XFILE_NOICA); assert X.shape == (len(Y), 652), X.shape
    def work(k):
        inp, t = k; tr, va, src, te = fold_rows(t, 'loso', SUB, VID); Xc = X[:, COLS[inp]]
        P, ep = select_and_retrain(Xc, Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'no-ICA {inp} participant {t}')
        return dict(P=P, te=te, epochs=ep) | clip_outputs(P, te, Y, VID)
    run_tasks([(i, t) for i in COLS for t in RUN], path, work, 'no-ICA')
elif __name__ == '__main__':
    R = {k: {s: [] for s in ('ica', 'noica')} for k in ('eeg', 'eye', 'early', 'late')}
    for t in SUBJECTS:
        o = {i: load_pred(ref(i, t)) for i in INPUTS}; n = {i: load_pred(path((i, t))) for i in COLS}
        for i in INPUTS: assert np.array_equal(o[i][0], o['eye'][0])
        for i in COLS: assert np.array_equal(n[i][0], o['eye'][0]), 'test rows differ from the main run'
        te = o['eye'][0]; m = lambda P: metrics(te, P, Y, VID, SUB)
        R['eeg']['ica'].append(m(o['eeg'][1])); R['eeg']['noica'].append(m(n['eeg'][1]))
        R['eye']['ica'].append(m(o['eye'][1])); R['eye']['noica'].append(m(o['eye'][1]))
        R['early']['ica'].append(m(o['eeg_eye'][1])); R['early']['noica'].append(m(n['eeg_eye'][1]))
        R['late']['ica'].append(m(late(o['eeg'][1], o['eye'][1], o['eeg_eye'][1]))); R['late']['noica'].append(m(late(n['eeg'][1], o['eye'][1], n['eeg_eye'][1])))
    R = {k: {s: np.array(v) for s, v in d.items()} for k, d in R.items()}       # (20, 4): window acc, macro-F1, balanced acc, clip acc
    rows = [('eeg', 'EEG only (620)'), ('early', 'Early fusion (652)'), ('late', 'Late fusion (3 models)')]
    st = {k: paired(R[k]['ica'][:, 0], R[k]['noica'][:, 0]) for k, _ in rows}; hp = holm([st[k][4] for k, _ in rows])
    md = ['# Ablation: without ICA cleaning (LOSO, 20 participants)', '',
          'Same pipeline with the ICA step left out. Gain = with ICA minus without ICA (window accuracy, points), 95 % bootstrap CI over',
          'participants; better = participants with higher accuracy with ICA; Wilcoxon signed-rank, Holm over the three comparisons.',
          'Eye-only model unchanged (eye features do not depend on ICA).', '',
          '| Model | Without ICA: window acc. (%) | With ICA (%) | Gain with ICA [95% CI] | Better with ICA | Holm p | Macro-F1 without / with | Clip acc. without / with |',
          '|---|---|---|---|---|---|---|---|']
    for j, (k, lab) in enumerate(rows):
        a, b = R[k]['ica'], R[k]['noica']; g, lo, hi, nb, _ = st[k]
        md.append(f'| {lab} | {b[:, 0].mean():.2f} ± {b[:, 0].std(ddof=1):.2f} | {a[:, 0].mean():.2f} ± {a[:, 0].std(ddof=1):.2f} | {g:+.2f} [{lo:.1f}, {hi:.1f}] | '
                  f'{nb}/20 | {hp[j]:.2g} | {b[:, 1].mean():.1f} / {a[:, 1].mean():.1f} | {b[:, 3].mean():.1f} / {a[:, 3].mean():.1f} |')
    md += ['', f'Eye only (unchanged): {R["eye"]["ica"][:, 0].mean():.2f} %.']
    import glob, json
    js = glob.glob(os.path.join(CACHE, 'eeg_features_noica', '*.json'))
    if js: md.append(f'Recordings processed without ICA: {sum(json.load(open(x)).get("no_ica", False) for x in js)} of {len(js)}.')
    XM = XFILE if os.path.exists(XFILE) else os.path.join(os.environ.get('ORIG_ROOT', SEED_ROOT), 'seed_embc_v29', 'cache', 'X_v29.npy')
    if os.path.exists(XM) and os.path.exists(XFILE_NOICA):          # sanity: only the EEG columns may differ
        a, b = np.load(XM, mmap_mode='r'), np.load(XFILE_NOICA, mmap_mode='r')
        md.append(f'Check against {os.path.basename(XM)}: eye columns identical: {bool(np.array_equal(a[:, 620:], b[:, 620:]))}; '
                  f'mean |difference| of EEG columns: {float(np.abs(a[:, :620] - b[:, :620]).mean()):.3f} SD.')
    # where does the extra EEG accuracy without ICA come from? (Section 3.2) - EEG-eye overlap of features and of errors
    Q = lambda a, b: ((a & b).sum() * (~a & ~b).sum() - (a & ~b).sum() * (~a & b).sum()) / ((a & b).sum() * (~a & ~b).sum() + (a & ~b).sum() * (~a & b).sum())
    ok = {s: [] for s in ('ica', 'noica', 'eye')}
    for t in SUBJECTS:
        te, Pe = load_pred(ref('eye', t)); y = Y[te]
        ok['eye'].append(Pe.argmax(1) == y); ok['ica'].append(load_pred(ref('eeg', t))[1].argmax(1) == y); ok['noica'].append(load_pred(path(('eeg', t)))[1].argmax(1) == y)
    ok = {k: np.concatenate(v) for k, v in ok.items()}; e = ok['eye']
    md += ['', '## Overlap between the EEG and eye models (windows pooled over participants)', '',
           '| EEG model | Both correct (%) | Only eye (%) | Only EEG (%) | Both wrong (%) | Yule Q |', '|---|---|---|---|---|---|']
    for k, lab in [('ica', 'with ICA'), ('noica', 'without ICA')]:
        c = ok[k]; md.append(f'| {lab} | {(c & e).mean()*100:.1f} | {(~c & e).mean()*100:.1f} | {(c & ~e).mean()*100:.1f} | {(~c & ~e).mean()*100:.1f} | {Q(c, e):.3f} |')
    if os.path.exists(XM) and os.path.exists(XFILE_NOICA):
        import json
        NM = json.load(open(XFILE_NOICA[:-4] + '_names.json')); E = np.asarray(a[:, 620:], np.float64); E = (E - E.mean(0)) / (E.std(0) + 1e-9)
        def cr(Xe):
            Xe = np.asarray(Xe, np.float64); Xe = (Xe - Xe.mean(0)) / (Xe.std(0) + 1e-9); return np.abs(Xe.T @ E) / len(Xe)
        ca, cb = cr(a[:, :620]), cr(b[:, :620]); en = [n.split('|')[1] for n in NM[620:]]
        md += ['', '## Correlation of EEG features with eye features (all windows)', '',
               f'- EEG features with |r| > 0.3 to any eye feature: with ICA {(ca.max(1) > .3).mean()*100:.1f} %, without ICA {(cb.max(1) > .3).mean()*100:.1f} %.']
        for k in ['blink_n', 'blink_dur', 'sacc_amp', 'gaze_dispersion', 'valid_frac']:
            j = en.index(k); md.append(f'- {k}: largest |r| with an EEG feature: with ICA {ca[:, j].max():.2f} ({NM[int(ca[:, j].argmax())]}), without ICA {cb[:, j].max():.2f} ({NM[int(cb[:, j].argmax())]}).')
    open(os.path.join(RES, 'NO_ICA.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
