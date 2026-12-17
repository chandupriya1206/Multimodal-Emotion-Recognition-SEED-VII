"""Figure 2 - window accuracy for each held-out participant (LOSO): EEG only, eye only, late fusion. Legend: mean ± SD (n - 1)."""
import numpy as np
from ana_common import *
D = load_index(); Y = D['Y']; L = model_preds('loso'); style(9)
fig, ax = plt.subplots(figsize=(10, 3.4)); x = np.arange(20); w = .27
for i, (k, lab) in enumerate([('eeg', 'EEG only'), ('eye', 'Eye only'), ('late', 'Late fusion')]):
    a = acc(L, k, Y); ax.bar(x + (i - 1) * w, a, w, color={'eeg': '#0072B2', 'eye': '#E69F00', 'late': '#7B4FA8'}[k], label=f'{lab} ({a.mean():.1f} ± {a.std(ddof=1):.1f}%)')
ax.axhline(100 / 7, ls=':', color='#666', lw=1, label='Chance (14.3%)')
ax.set_xticks(x); ax.set_xticklabels([f'P{i}' for i in SUBJECTS]); ax.set_xlim(-.6, 19.6); ax.set_ylim(0, 100)
ax.set_xlabel('Held-out participant'); ax.set_ylabel('Window accuracy (%)'); ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(.5, -.2))
fig.tight_layout(); save(fig, 'fig2_per_participant.png')
