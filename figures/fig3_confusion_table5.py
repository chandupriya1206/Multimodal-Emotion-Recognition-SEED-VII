"""Figure 3 (confusion matrices), Table 5 (share of windows and recall per emotion) and the numbers of Section 3.4.
Confusion matrices pool the test windows of the 20 held-out participants (LOSO), rows normalised to 100 %.
Recall per emotion: pooled windows (LOSO; unseen clips for the last column). Negative-emotion confusions: per participant, mean share of a
negative emotion's windows assigned to each other negative emotion vs to each non-negative emotion; Wilcoxon over participants."""
import numpy as np
from scipy.stats import wilcoxon, spearmanr
from matplotlib.colors import LinearSegmentedColormap
from ana_common import *
D = load_index(); Y, VID, SUB = D['Y'], D['VID'], D['SUB']; L = model_preds('loso'); U = model_preds('unseen'); style(8.5)
def cm(lst, k):
    C = np.zeros((7, 7))
    for o in lst: te, P = o[k]; np.add.at(C, (Y[te], P.argmax(1)), 1)
    return C / C.sum(1, keepdims=True) * 100
cmap = LinearSegmentedColormap.from_list('b', ['#FFFFFF', '#C6DBEF', '#4292C6', '#08306B'])
fig = plt.figure(figsize=(9.6, 3.5)); gs = fig.add_gridspec(1, 3, wspace=.18)
for j, (k, ttl) in enumerate([('eeg', 'a  EEG only'), ('eye', 'b  Eye only'), ('late', 'c  Late fusion')]):
    ax = fig.add_subplot(gs[j]); M = cm(L, k); ax.imshow(M, cmap=cmap, vmin=0, vmax=85)
    for a in range(7):
        for b in range(7):
            if M[a, b] >= 5: ax.text(b, a, f'{M[a, b]:.0f}', ha='center', va='center', fontsize=6.6, color='white' if M[a, b] > 50 else '#222')
    ax.set_xticks(range(7)); ax.set_xticklabels(EMO_SHORT, fontsize=7); ax.set_yticks(range(7)); ax.set_yticklabels(EMO if j == 0 else [''] * 7, fontsize=7.5)
    ax.set_xlabel('predicted'); ax.set_title(f'{ttl}\nmean recall {np.mean(np.diag(M)):.1f}%', loc='left', fontsize=8.5, fontweight='bold')
    if j == 0: ax.set_ylabel('true')
    [sp.set_visible(False) for sp in ax.spines.values()]; ax.tick_params(length=0)
save(fig, 'fig3_confusion.png')
R = {k: np.diag(cm(L, k)) for k in ['eeg', 'eye', 'late']}; RU = np.diag(cm(U, 'late')); share = np.bincount(Y, minlength=7) / len(Y) * 100
md = ['# Table 5 - share of windows and window recall (%) per emotion', '', '| Emotion | Windows (%) | EEG | Eye | Late fusion | Late fusion, unseen clips |', '|---|---|---|---|---|---|']
md += [f'| {EMO[k]} | {share[k]:.1f} | {R["eeg"][k]:.1f} | {R["eye"][k]:.1f} | {R["late"][k]:.1f} | {RU[k]:.1f} |' for k in range(7)]
r, p = spearmanr(share, R['late']); md += ['', f'Share of windows vs late-fusion recall over the 7 emotions: Spearman rho = {r:.2f}, p = {p:.2f}']
CL = cm(L, 'late'); CE = cm(L, 'eeg')
md += [f'Neutral recall: eye {R["eye"][2]:.1f}%, EEG {R["eeg"][2]:.1f}% (EEG: Neutral -> Sad {CE[2, 3]:.1f}%)']
oth = lambda C, i: sorted(((C[i, j], EMO[j]) for j in range(7) if j != i), reverse=True)[:2]
for i in [4, 5, 0, 1]: md.append(f'{EMO[i]} -> ' + ', '.join(f'{n} {v:.1f}%' for v, n in oth(CL, i)))
pp = []
for o in L:
    te, P = o['late']; C = np.zeros((7, 7)); np.add.at(C, (Y[te], P.argmax(1)), 1); C = C / C.sum(1, keepdims=True) * 100
    pp.append((np.mean([C[i, j] for i in NEG for j in NEG if i != j]), np.mean([C[i, j] for i in NEG for j in range(7) if j not in NEG])))
pp = np.array(pp); md.append(f'Negative emotion -> another negative emotion {pp[:, 0].mean():.1f}% per class pair vs -> non-negative {pp[:, 1].mean():.1f}% '
                             f'(higher for {(pp[:, 0] > pp[:, 1]).sum()}/20, Wilcoxon p = {wilcoxon(pp[:, 0], pp[:, 1]).pvalue:.2g})')
cr = np.zeros((7, 2))
for o in L:
    te, P = o['late']
    for v in np.unique(VID[te]): m = VID[te] == v; y = Y[te][m][0]; cr[y, 0] += P[m].mean(0).argmax() == y; cr[y, 1] += 1
md.append('Clip-level recall (late fusion): ' + ', '.join(f'{EMO[k]} {cr[k, 0] / cr[k, 1] * 100:.1f}%' for k in range(7)))
write('TABLE5_PER_EMOTION.md', md)
