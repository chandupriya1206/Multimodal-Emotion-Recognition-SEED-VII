"""Feature-group importance by retraining (Section 3.2): one group of features is removed and the model of that modality is retrained with
the same TabM recipe, LOSO folds, validation participants and seeds as step 4; importance = accuracy of the full model minus accuracy
without the group (the full models are the main LOSO run, predictions/loso_eeg_*, loso_eye_*).
  EEG model (620 features), bands:   delta, theta, alpha, beta, gamma - DE of that band and the band-specific measures (relative theta/alpha
                                     power, periodic alpha); permutation entropy and Higuchi FD are broadband and stay in every model
  EEG model (620 features), regions: frontal, central, temporal, parietal, occipital - all 10 measures of the channels of the region
  eye model (32 features), types:    pupil, blinks, fixations, saccades, gaze, recording quality
Usage:  python exp_importance.py check     exit code 1 if the main LOSO predictions are missing
        python exp_importance.py           train (resumable; run several copies in parallel)
        python exp_importance.py report    -> results/IMPORTANCE.md"""
import os, sys, json, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, metrics, paired, holm, clip_outputs
from splits import fold_rows
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; OUTD = exp_dir('importance')
ref = lambda i, t: os.path.join(PRED, f'loso_{i}_t{t:02d}.npz')
OUTD2 = exp_dir('importance_eye_v2')
path = lambda k: os.path.join(OUTD2 if k[0] in REGROUPED else OUTD, f'{k[0]}_t{k[1]:02d}.npz')
REGION = {'frontal': 'FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8',
          'central': 'FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6',
          'temporal': 'FT7 FT8 T7 T8 TP7 TP8',
          'parietal': 'CP5 CP3 CP1 CPZ CP2 CP4 CP6 P7 P5 P3 P1 PZ P2 P4 P6 P8',
          'occipital': 'PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 OZ O2 CB2'}
BAND = {'delta': ['DE_delta'], 'theta': ['DE_theta', 'relpow_theta'], 'alpha': ['DE_alpha', 'relpow_alpha', 'periodic_alpha'],
        'beta': ['DE_beta'], 'gamma': ['DE_gamma']}
EYE = EYE_TYPES                                                   # config.py (names of the supplied e12-e23 there)
REGROUPED = {'eye_blinks', 'eye_fixations', 'eye_saccades'}          # re-run 17 Nov with the corrected e12-e23 assignment

def groups():
    NM = json.load(open(XFILE[:-4] + '_names.json')); meas = np.array([n.split('|')[0] for n in NM[:620]]); ch = np.array([n.split('|')[1].upper() for n in NM[:620]])
    en = [n.split('|')[1] for n in NM[620:]]; G = {}
    for r, s in REGION.items(): G[f'region_{r}'] = ('eeg', np.where(np.isin(ch, s.split()))[0])
    for b, ms in BAND.items(): G[f'band_{b}'] = ('eeg', np.where(np.isin(meas, ms))[0])
    for e, fs in EYE.items(): G[f'eye_{e}'] = ('eye', np.array([en.index(f) for f in fs]))
    assert sum(len(v[1]) for k, v in G.items() if k.startswith('region_')) == 620, 'regions must cover the 62 channels once'
    assert sorted(np.concatenate([v[1] for k, v in G.items() if k.startswith('eye_')])) == list(range(32)), 'eye types must cover the 32 features once'
    return G

if __name__ == '__main__' and 'check' in sys.argv:
    V29X = os.path.join(os.environ.get('ORIG_ROOT', SEED_ROOT), 'seed_embc_v29', 'cache', 'X_v29.npy')
    if not os.path.exists(XFILE) and os.path.exists(V29X):
        import shutil; shutil.copy(V29X, XFILE); shutil.copy(XFILE_NOICA[:-4] + '_names.json', XFILE[:-4] + '_names.json'); print(f'copied {V29X} -> {XFILE}')
    if not os.path.exists(XFILE): print(f'ERROR: {XFILE} missing - run run_all.bat (steps 0-3) first'); sys.exit(1)
    G = groups(); print('groups: ' + ', '.join(f'{k} ({len(v[1])})' for k, v in G.items()))
    miss = [ref(i, t) for i in ('eeg', 'eye') for t in SUBJECTS if not os.path.exists(ref(i, t))]
    print(f'main LOSO predictions (EEG, eye): {40 - len(miss)}/40 present'); sys.exit(1 if miss else 0)
elif __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    X = np.load(XFILE); assert X.shape == (len(Y), 652), X.shape; G = groups()
    def work(k):
        g, t = k; mod, drop = G[g]; base = np.arange(620) if mod == 'eeg' else np.arange(620, 652)
        keep = np.setdiff1d(base, drop if mod == 'eeg' else 620 + drop); tr, va, src, te = fold_rows(t, 'loso', SUB, VID)
        P, ep = select_and_retrain(np.ascontiguousarray(X[:, keep]), Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'importance {g} participant {t}')
        return dict(P=P, te=te, epochs=ep, n_features=len(keep)) | clip_outputs(P, te, Y, VID)
    order = [g for g in G if g in REGROUPED] + [g for g in G if g.startswith('eye_') and g not in REGROUPED] + [g for g in G if g.startswith('band_')] + [g for g in G if g.startswith('region_')]
    run_tasks([(g, t) for g in order for t in RUN], path, work, 'importance')
elif __name__ == '__main__':
    G = groups(); acc = lambda f: metrics(*load_pred(f), Y, VID, SUB)[0]
    full = {i: np.array([acc(ref(i, t)) for t in SUBJECTS]) for i in ('eeg', 'eye')}
    md = ['# Feature-group importance by retraining (LOSO, 20 participants; window accuracy)', '',
          f'Full models: EEG {full["eeg"].mean():.2f} %, eye {full["eye"].mean():.2f} %. Importance = full minus without the group (points), 95 % bootstrap CI;',
          'participants = number with lower accuracy without the group; Wilcoxon signed-rank, Holm within each family (bands, regions, eye types).']
    for fam, title in [('band_', 'EEG model - frequency bands'), ('region_', 'EEG model - scalp regions'), ('eye_', 'Eye model - feature types')]:
        ks = [k for k in G if k.startswith(fam)]; mod = G[ks[0]][0]
        st = {k: paired(full[mod], np.array([acc(path((k, t))) for t in SUBJECTS])) for k in ks}; hp = holm([st[k][4] for k in ks])
        md += ['', f'## {title}', '', '| Removed group (features) | Accuracy without (%) | Importance (points) [95% CI] | Participants lower | Holm p |', '|---|---|---|---|---|']
        for j, k in sorted(enumerate(ks), key=lambda x: -st[x[1]][0]):
            g, lo, hi, nb, _ = st[k]
            md.append(f'| {k[len(fam):]} ({len(G[k][1])}) | {full[mod].mean() - g:.2f} | {g:+.2f} [{lo:.1f}, {hi:.1f}] | {nb}/20 | {hp[j]:.2g} |')
    open(os.path.join(RES, 'IMPORTANCE.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
