"""Figure 1 - pipeline diagram (static; no data needed). -> outputs/figures/fig1_pipeline.png / .pdf"""
import os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUTF = os.path.join(os.environ.get('SEED7_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')), 'figures'); os.makedirs(OUTF, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
INK, MUT = '#1f2328', '#57606a'
C = {'eeg': ('#e7f1fb', '#2f6fb3'), 'eye': ('#e5f4e4', '#2e7d32'), 'shared': ('#f0efec', '#6e6e6e'), 'model': ('#f9eeda', '#b26b00'), 'out': ('#efedff', '#5b4fc4')}
fig, ax = plt.subplots(figsize=(7.2, 3.8)); ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis('off')
def box(x, y, w, h, title, sub, kind):
    f, e = C[kind]; ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.0', fc=f, ec=e, lw=1.0))
    ax.text(x + w / 2, y + h - 1.6, title, ha='center', va='top', fontsize=6.7, fontweight='bold', color=INK)
    if sub: ax.text(x + w / 2, y + h - 4.6, sub, ha='center', va='top', fontsize=6.0, color=MUT, linespacing=1.3)
def arrow(x0, y0, x1, y1): ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color='#444', lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
ax.text(0.2, 45, 'EEG', fontsize=8, fontweight='bold', color=C['eeg'][1], rotation=90, va='center')
ax.text(0.2, 9, 'Eye', fontsize=8, fontweight='bold', color=C['eye'][1], rotation=90, va='center')
h = 13; y = 38.5
box(3, y, 12.5, h, 'Raw EEG', '62 channels\n1000 Hz', 'eeg')
box(18.5, y, 17, h, 'Preprocessing', '0.1–70 Hz band-pass\n50 Hz notch, 200 Hz\ncommon average ref.', 'eeg')
box(38.5, y, 17, h, 'ICA + ICLabel', 'extended infomax;\nremove components\nwith P(eye) > 0.5', 'eeg')
box(58.5, y, 19, h, 'EEG features', '620 per 4-s window:\n62 ch × DE (5 bands),\nrel. θ and α, periodic α,\nperm. entropy, HFD', 'eeg')
for a, b in [(15.8, 18.5), (35.8, 38.5), (55.8, 58.5)]: arrow(a, y + h / 2, b - 0.3, y + h / 2)
y2 = 2.5
box(3, y2, 12.5, h, 'Raw eye data', 'Tobii Pro Fusion\n250 Hz', 'eye')
box(18.5, y2, 59, h, 'Eye features (32 per 4-s window, aligned with EEG)',
    '20 computed from the raw data: pupil (5), blinks (2), gaze (5),\nfixations (4), saccades (2), data quality and head distance (2)\n+ 12 supplied fixation, saccade and blink features (e12–e23)', 'eye')
arrow(15.8, y2 + h / 2, 18.2, y2 + h / 2)
box(58.5, 19.5, 19, 15.5, 'Normalise + smooth', 'z-score per feature:\nEEG per participant\n× session; eye per\nparticipant; LDS\nwithin each clip', 'shared')
arrow(68, y - 0.3, 68, 35.3); arrow(68, y2 + h + 0.3, 68, 19.2)
mx, mw, mh = 80.5, 16.5, 8
ys = [43, 31.5, 20]
for t, s_, yy in zip(['TabM: EEG', 'TabM: EEG + eye', 'TabM: eye'], ['620 features', '652 (early fusion)', '32 features'], ys):
    box(mx, yy, mw, mh, t, s_, 'model'); arrow(77.8, 27.25, mx - 0.3, yy + mh / 2)
box(80.5, 2.5, 16.5, 11, 'Late fusion', 'product rule over\nthe three models\n→ 7 emotions', 'out')
for yy in ys: ax.plot([mx + mw + 0.3, 98.8], [yy + mh / 2] * 2, color='#444', lw=0.8)
ax.plot([98.8, 98.8], [ys[0] + mh / 2, 8], color='#444', lw=0.8); arrow(98.8, 8, mx + mw + 0.35, 8)
fig.savefig(os.path.join(OUTF, 'fig1_pipeline.png'), dpi=600, bbox_inches='tight', facecolor='white'); fig.savefig(os.path.join(OUTF, 'fig1_pipeline.pdf'), bbox_inches='tight')
print('-> figures/fig1_pipeline.png / .pdf')
