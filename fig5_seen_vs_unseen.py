"""Figure 5 and Section 3.5 - accuracy on the same 20 test clips of each held-out participant when the clips were seen in training through
the other participants (step4 'loso', restricted to those clips) and when they were removed from training (step4 'unseen').
Half-violins: kernel density over the 20 participants; black bar: interquartile range; white dot: median; grey lines join each
participant's two values; number above: mean change (percentage points). Wilcoxon over participants."""
import numpy as np
from scipy.stats import gaussian_kde, wilcoxon
from ana_common import *
D = load_index(); Y, VID = D['Y'], D['VID']; L = model_preds('loso'); U = model_preds('unseen'); style(8.5); rng = np.random.default_rng(0)
def pp(k):
    a, b = [], []
    for o, u in zip(L, U):
        (ts, Ps), (tn, Pn) = o[k], u[k]; m = np.isin(VID[ts], np.unique(VID[tn]))
        a.append((Ps[m].argmax(1) == Y[ts][m]).mean() * 100); b.append((Pn.argmax(1) == Y[tn]).mean() * 100)
    return np.array(a), np.array(b)
fig, ax = plt.subplots(figsize=(7.4, 3.6)); labs = [('eeg', 'EEG only'), ('eye', 'Eye only'), ('early', 'Early fusion'), ('late', 'Late fusion')]; md = ['# Seen vs unseen test clips (same 20 clips per participant)', '']
for i, (k, l) in enumerate(labs):
    a, b = pp(k); x0 = i * 2.2; md.append(f'- {l}: seen {a.mean():.1f}% -> unseen {b.mean():.1f}% ({(b - a).mean():+.1f} points, lower for {(b < a).sum()}/20, Wilcoxon p = {wilcoxon(a, b).pvalue:.2g})')
    for x, v, side, col in [(x0, a, -1, '#7A93AC'), (x0 + .9, b, 1, MC[k])]:
        ys = np.linspace(v.min() - 5, v.max() + 5, 200); w = gaussian_kde(v)(ys); w = w / w.max() * .38
        ax.fill_betweenx(ys, x + side * .12, x + side * (.12 + w), color=col, alpha=.35, lw=0)
        q1, md_, q3 = np.percentile(v, [25, 50, 75]); ax.plot([x, x], [q1, q3], color='#222', lw=3.2, solid_capstyle='butt'); ax.scatter(x, md_, s=14, color='white', zorder=6, edgecolor='#222', lw=.8)
    for p_ in range(20): ax.plot([x0 - .02, x0 + .92], [a[p_], b[p_]], color='#999', lw=.5, alpha=.5, zorder=1)
    ax.scatter(np.full(20, x0) + rng.uniform(-.05, .05, 20), a, s=8, color='#7A93AC', zorder=4, lw=0); ax.scatter(np.full(20, x0 + .9) + rng.uniform(-.05, .05, 20), b, s=8, color=MC[k], zorder=4, lw=0)
    ax.text(x0 + .45, 99, f'{(b - a).mean():+.1f}', ha='center', fontsize=8.5, fontweight='bold', color=MC[k])
ax.set_xticks([i * 2.2 + .45 for i in range(4)]); ax.set_xticklabels([l for _, l in labs]); ax.set_ylim(0, 104); ax.set_ylabel('accuracy (%), same 20 test clips')
ax.text(-.5, 3, 'left: clip seen in training (through other participants)    right: clip new to the model', fontsize=7.2, color='#555')
fig.tight_layout(); save(fig, 'fig5_seen_vs_unseen.png'); write('SEEN_VS_UNSEEN.md', md)
