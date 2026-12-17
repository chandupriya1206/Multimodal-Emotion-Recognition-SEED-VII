"""Mean +- SD (over the 20 participants, ddof=1; over the 6 splits for 'Training on 25%') for every entry of Tables 3-7.
Only reads saved predictions; no training.  Put in C:\\SEED VII\\SEED7_public and run:  python sd_tables.py   -> results/SD_TABLES.md"""
import os, numpy as np
from config import *
from exp_common import load_index, load_pred, late, metrics, paired
D = load_index(); Y, SUB, VID = D['Y'], D['SUB'], D['VID']
EMO = ['Happiness', 'Surprise', 'Neutral', 'Sadness', 'Disgust', 'Fear', 'Anger']
f = lambda x: f'{np.mean(x):.2f} ± {np.std(x, ddof=1):.2f}'
md = ['# Mean ± SD for Tables 3-7 (SD over participants, ddof = 1, unless stated)', '']

def ours(proto):                                   # per participant: eeg, eye, early, late -> (te, P)
    out = []
    for t in SUBJECTS:
        o = {k: load_pred(os.path.join(PRED, f'{proto}_{n}_t{t:02d}.npz')) for k, n in [('eeg', 'eeg'), ('eye', 'eye'), ('early', 'eeg_eye')]}
        o['late'] = (o['early'][0], late(o['early'][1], o['eeg'][1], o['eye'][1])); out.append(o)
    return out
L, U = ours('loso'), ours('unseen')
M = lambda lst, k: np.array([metrics(o[k][0], o[k][1], Y, VID, SUB) for o in lst])   # cols: window, macro-F1, balanced, clip

# Table 3
md += ['## Table 3', '', '| Model | Window acc. | Macro-F1 | Clip acc. | Unseen clips: window acc. |', '|---|---|---|---|---|']
for k, lab in [('late', 'Late fusion'), ('early', 'Early fusion'), ('eye', 'Eye only'), ('eeg', 'EEG only')]:
    a, b = M(L, k), M(U, k); md.append(f'| {lab} | {f(a[:, 0])} | {f(a[:, 1])} | {f(a[:, 3])} | {f(b[:, 0])} |')

# Table 4
SD_ = os.path.join(PRED, 'exp', 'supplied')
S = []
for t in SUBJECTS:
    o = {k: load_pred(os.path.join(SD_, f'{n}_t{t:02d}.npz')) for k, n in [('eeg', 'eeg'), ('eye', 'eye'), ('early', 'all')]}
    o['late'] = (o['early'][0], late(o['early'][1], o['eeg'][1], o['eye'][1])); S.append(o)
md += ['', '## Table 4', '', '| Input | Supplied | Ours | Gain (points) | Clip acc., supplied | Clip acc., ours |', '|---|---|---|---|---|---|']
for k, lab in [('eeg', 'EEG only'), ('eye', 'Eye only'), ('early', 'Early fusion'), ('late', 'Late fusion')]:
    a, b = M(S, k), M(L, k); md.append(f'| {lab} | {f(a[:, 0])} | {f(b[:, 0])} | {f(b[:, 0] - a[:, 0])} | {f(a[:, 3])} | {f(b[:, 3])} |')

# Table 5
AB = os.path.join(PRED, 'exp', 'ablation'); acc = lambda p: metrics(*load_pred(p), Y, VID, SUB)[0]
early = M(L, 'early')[:, 0]
md += ['', '## Table 5', '', '| Feature group | Alone | Change when removed (points) |', '|---|---|---|']
for g, lab in [('DE', 'EEG: DE, five bands (310)'), ('RelPow', 'EEG: relative θ and α power (124)'), ('HFD', 'EEG: Higuchi fractal dimension (62)'),
               ('PAlpha', 'EEG: periodic α above 1/f (62)'), ('PE', 'EEG: permutation entropy (62)'), ('EyeRaw', 'Eye: raw features (20)'), ('EyeOff', 'Eye: supplied features (12)')]:
    al = np.array([acc(os.path.join(AB, f'alone_{g}_t{t:02d}.npz')) for t in SUBJECTS])
    dr = np.array([acc(os.path.join(AB, f'drop_{g}_t{t:02d}.npz')) for t in SUBJECTS])
    md.append(f'| {lab} | {f(al)} | {f(dr - early)} |')

# Table 6
def rec(lst, k):
    R = np.full((len(lst), 7), np.nan)
    for i, o in enumerate(lst):
        y = Y[o[k][0]]; p = o[k][1].argmax(1)
        for c in range(7):
            if (y == c).any(): R[i, c] = (p[y == c] == c).mean() * 100
    return R
def pooled(lst, k):
    y = np.concatenate([Y[o[k][0]] for o in lst]); p = np.concatenate([o[k][1].argmax(1) for o in lst]); return [(p[y == c] == c).mean() * 100 for c in range(7)]
cols = [(L, 'eeg', 'EEG'), (L, 'eye', 'Eye'), (L, 'late', 'Late fusion'), (U, 'late', 'Late fusion, unseen clips')]
RR = [rec(l, k) for l, k, _ in cols]; PP = [pooled(l, k) for l, k, _ in cols]
md += ['', '## Table 6 (per-participant recall: mean ± SD; pooled value as in the table in brackets)', '',
       '| Emotion | ' + ' | '.join(c[2] for c in cols) + ' |', '|---' * (len(cols) + 1) + '|']
for c in range(7):
    md.append(f'| {EMO[c]} | ' + ' | '.join(f'{np.nanmean(R[:, c]):.1f} ± {np.nanstd(R[:, c], ddof=1):.1f} ({P[c]:.1f})' for R, P in zip(RR, PP)) + ' |')

# Table 7
import exp_protocols as EP
NAME = {'losoS': 'LOSO within session', 'rnd5': 'Random 5-fold, participant-clip pairs', 'p25': 'Training on 25% of participants (SD over 6 splits)',
        'sd4': 'Subject-dependent 4-fold', 'pool4': 'Pooled 4-fold', 'xsess': 'Cross-session', 't10_5_5': 'Trials 10/5/5 (balanced accuracy)'}
md += ['', '## Table 7', '', '| Protocol | EEG | Eye | Late fusion |', '|---|---|---|---|']
for p in ['losoS', 'rnd5', 'p25', 'sd4', 'pool4', 'xsess', 't10_5_5']:
    j = 2 if p == 't10_5_5' else 0; row = {}
    for inp in ['eeg', 'eye', 'late']:
        G = []
        for a, b in EP.SPLITS[p]:
            if inp == 'late':
                LL = [load_pred(EP.path((p, a, b, i))) for i in INPUTS]; G.append((LL[0][0], late(*(x[1] for x in LL))))
            else: G.append(load_pred(EP.path((p, a, b, inp))))
        if p == 'p25': V = np.array([metrics(t_, P_, Y, VID, SUB)[j] for t_, P_ in G])
        else:
            te = np.concatenate([g[0] for g in G]); P = np.concatenate([g[1] for g in G])
            V = np.array([metrics(te[SUB[te] == s], P[SUB[te] == s], Y, VID, SUB)[j] for s in np.unique(SUB[te])])
        row[inp] = f(V)
    md.append(f"| {NAME[p]} | {row['eeg']} | {row['eye']} | {row['late']} |")
md.append(''); md.append('LOSO all sessions and LOSO unseen clips: see Table 3.')
os.makedirs(RES, exist_ok=True); open(os.path.join(RES, 'SD_TABLES.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
