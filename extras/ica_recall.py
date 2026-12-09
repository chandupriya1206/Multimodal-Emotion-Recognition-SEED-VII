"""Per-emotion recall with vs without ICA (LOSO, same 20 participants and test windows). Paired Wilcoxon, Holm over 7 emotions.
Run from C:\\SEED VII\\SEED7_public:  python extras\\ica_recall.py   -> outputs/results/ICA_RECALL.md"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from exp_common import load_index, load_pred, late, holm
from scipy.stats import wilcoxon
Y = load_index()['Y']; N = os.path.join(PRED, 'exp', 'no_ica')
EMO = ['Happy', 'Surprise', 'Neutral', 'Sad', 'Disgust', 'Fear', 'Anger']
p = lambda ica, m, t: os.path.join(PRED, f'loso_{m}_t{t:02d}.npz') if (ica or m == 'eye') else os.path.join(N, f'{m}_t{t:02d}.npz')
md = ['# Recall with vs without ICA (LOSO, 20 participants, same windows)', '']
for name, ms in [('EEG only', ['eeg']), ('Early fusion', ['eeg_eye']), ('Late fusion', ['eeg', 'eye', 'eeg_eye'])]:
    R = {0: [], 1: []}
    for t in SUBJECTS:
        for ica in (0, 1):
            L = [load_pred(p(ica, m, t)) for m in ms]; te = L[0][0]; P = late(*(x[1] for x in L)) if len(L) > 1 else L[0][1]
            y = Y[te]; yp = P.argmax(1); R[ica].append([(yp[y == k] == k).mean() * 100 for k in range(7)])
    A, B = np.array(R[1]), np.array(R[0]); d = A - B; pv = [wilcoxon(d[:, k]).pvalue for k in range(7)]; h = holm(pv)
    md += [f'## {name}', '', '| emotion | without ICA | with ICA | change | better with ICA | p | Holm p |', '|---|---|---|---|---|---|---|']
    md += [f'| {EMO[k]} | {B[:, k].mean():.1f} | {A[:, k].mean():.1f} | {d[:, k].mean():+.1f} | {(d[:, k] > 0).sum()}/20 | {pv[k]:.2g} | {h[k]:.2g} |' for k in range(7)] + ['']
open(os.path.join(RES, 'ICA_RECALL.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
