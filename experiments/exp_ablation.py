"""Table 4 - feature-group ablation. Same LOSO folds, validation split, seeds and TabM recipe as step4 (loso).
Groups (from X_names.json): DE (5 bands, 310), RelPow (relative theta and alpha power, 124), PE (permutation entropy, 62), HFD (Higuchi
fractal dimension, 62), PAlpha (periodic alpha above 1/f, 62), EyeRaw (20 raw eye features), EyeOff (12 supplied eye features e12-e23).
  alone_<G>: the group on its own (compared with all EEG features (620) for EEG groups, all eye features (32) for eye groups)
  drop_<G> : all 652 features without the group (compared with the early-fusion model, 652)
Usage:  python exp_ablation.py            train (resumable; run several copies in parallel)
        python exp_ablation.py report     -> results/TABLE4_ABLATION.md (needs the step4 loso predictions too)"""
import os, sys, json, numpy as np
from config import *
from exp_common import load_index, exp_dir, run_tasks, load_pred, metrics, holm, clip_outputs
from splits import fold_rows
from scipy.stats import wilcoxon
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']; OUTD = exp_dir('ablation')
NAMES = json.load(open(XFILE[:-4] + '_names.json')); assert len(NAMES) == 652
def grp(n):
    m = n.split('|')[0]
    return {'relpow_theta': 'RelPow', 'relpow_alpha': 'RelPow', 'permutation_entropy': 'PE', 'higuchi_fd': 'HFD', 'periodic_alpha': 'PAlpha',
            'eyeraw': 'EyeRaw', 'eye_official': 'EyeOff'}.get(m, 'DE' if m.startswith('DE_') else None)
G = np.array([grp(n) for n in NAMES])
SIZE = {'DE': 310, 'RelPow': 124, 'PE': 62, 'HFD': 62, 'PAlpha': 62, 'EyeRaw': 20, 'EyeOff': 12}
for g, k in SIZE.items(): assert (G == g).sum() == k, (g, (G == g).sum())
JOBS = {f'alone_{g}': np.where(G == g)[0] for g in SIZE} | {f'drop_{g}': np.where(G != g)[0] for g in SIZE}
path = lambda k: os.path.join(OUTD, f'{k[0]}_t{k[1]:02d}.npz')
LAB = {'DE': 'EEG: DE, five bands (310)', 'RelPow': 'EEG: relative θ and α power (124)', 'HFD': 'EEG: Higuchi fractal dimension (62)',
       'PAlpha': 'EEG: periodic α above 1/f (62)', 'PE': 'EEG: permutation entropy (62)', 'EyeRaw': 'Eye: raw features (20)', 'EyeOff': 'Eye: supplied features (12)'}

if __name__ == '__main__' and 'report' not in sys.argv:
    from tabm_core import select_and_retrain
    X = np.load(XFILE)
    def work(k):
        job, t = k; tr, va, src, te = fold_rows(t, 'loso', SUB, VID)
        P, ep = select_and_retrain(X[:, JOBS[job]], Y, SUB, tr, va, src, te, 100 + t, 200 + t, EPOCHS, stage=f'ablation {job} participant {t}')
        return dict(P=P, te=te, epochs=ep) | clip_outputs(P, te, Y, VID)
    run_tasks([(j, t) for j in JOBS for t in RUN], path, work, 'ablation')
elif __name__ == '__main__':
    acc = lambda f: metrics(*load_pred(f), Y, VID, SUB)[0]
    ref = {i: np.array([acc(os.path.join(PRED, f'loso_{i}_t{t:02d}.npz')) for t in SUBJECTS]) for i in INPUTS}
    alone = {g: np.array([acc(path((f'alone_{g}', t))) for t in SUBJECTS]) for g in SIZE}
    drop = {g: np.array([acc(path((f'drop_{g}', t))) for t in SUBJECTS]) for g in SIZE}
    pa = [wilcoxon(alone[g] - ref['eye' if g.startswith('Eye') else 'eeg']).pvalue for g in SIZE]
    pd = [wilcoxon(drop[g] - ref['eeg_eye']).pvalue for g in SIZE]; ha, hd = holm(pa), holm(pd)
    md = ['# Table 4 - feature-group ablation (LOSO, 20 participants; window accuracy)', '',
          f'References: all EEG {ref["eeg"].mean():.2f} %, all eye {ref["eye"].mean():.2f} %, all 652 {ref["eeg_eye"].mean():.2f} %. Wilcoxon, Holm over the 7 groups.', '',
          '| Feature group (features) | Alone (%) | Alone vs whole modality (points, Holm p) | Change when removed (points) | Participants lower | Holm p |', '|---|---|---|---|---|---|']
    for i, g in enumerate(LAB):
        k = list(SIZE).index(g); r = ref['eye' if g.startswith('Eye') else 'eeg']; dd = drop[g] - ref['eeg_eye']
        md.append(f'| {LAB[g]} | {alone[g].mean():.2f} ± {alone[g].std(ddof=1):.2f} | {(alone[g] - r).mean():+.2f} ({ha[k]:.2g}) | {dd.mean():+.2f} | {(dd < 0).sum()}/20 | {hd[k]:.2g} |')
    open(os.path.join(RES, 'TABLE4_ABLATION.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
