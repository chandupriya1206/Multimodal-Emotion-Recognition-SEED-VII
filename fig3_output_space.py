"""Figure 3 - held-out participants' clips in the output space of the models (LOSO). For every participant-clip pair, the late-fusion
log-probabilities of the seven emotions are averaged over the clip's windows (1,600 seven-value vectors per panel) and projected with
t-SNE (perplexity 35, PCA initialisation, seed 0). Filled markers: clip classified correctly (mean fused probability over the clip);
open: misclassified. Labels at the median position of each emotion's correctly classified clips.
(a) features supplied with the dataset (exp_supplied_features.py), (b) our features (step 4). Same TabM recipe and folds."""
import os, numpy as np
from sklearn.manifold import TSNE
from ana_common import *
D = load_index(); Y, VID = D['Y'], D['VID']; style(8.5)
def clips(lst):
    F, Lb, ok = [], [], []
    for o in lst:
        te, P = o['late']; lp = np.log(P + 1e-12)
        for v in np.unique(VID[te]):
            m = VID[te] == v; F.append(lp[m].mean(0)); Lb.append(Y[te][m][0]); ok.append(P[m].mean(0).argmax() == Y[te][m][0])
    return np.array(F), np.array(Lb), np.array(ok)
A = clips(model_preds(pred_dir=os.path.join(PRED, 'exp', 'supplied'), pattern='{inp}_t{t:02d}.npz', names=dict(eeg='eeg', eye='eye', early='all')))
B = clips(model_preds('loso'))
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.9))
for ax, (F, Lb, ok), ttl in zip(axs, [A, B], ['a  Supplied features', 'b  Our features']):
    E = TSNE(2, perplexity=35, init='pca', random_state=0).fit_transform(F)
    for k in range(7):
        m = Lb == k; ax.scatter(*E[m & ok].T, s=6, color=EC[k], alpha=.85, lw=0); ax.scatter(*E[m & ~ok].T, s=8, facecolor='none', edgecolor=EC[k], lw=.6, alpha=.9)
        ax.text(*np.median(E[m & ok], 0), EMO[k], fontsize=7.8, fontweight='bold', color='#111', ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.15', fc='white', ec=EC[k], lw=.8, alpha=.85))
    ax.set_title(f'{ttl}\nclip accuracy {ok.mean() * 100:.2f}% (held-out participants)', loc='left', fontsize=9, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; print(ttl, f'clip accuracy {ok.mean() * 100:.2f}%')
fig.tight_layout(); save(fig, 'fig3_output_space.png')
