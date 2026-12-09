"""Figure 4 - approximate positions of the seven emotions in valence-arousal space (illustrative, circumplex model of affect;
Russell 1980). Positions are qualitative and were not measured in this study."""
from ana_common import *
style(10)
POS = {'Happiness': (.63, .66), 'Surprise': (0, .57), 'Neutral': (0, 0), 'Sadness': (-.70, -.67), 'Disgust': (-.60, .26), 'Fear': (-.68, .77), 'Anger': (-.81, .50)}
fig, ax = plt.subplots(figsize=(4.8, 4.4))
for (x0, y0), c in [((-1, 0), '#FADBE1'), ((0, 0), '#D9E8FC'), ((-1, -1), '#E6DFF5'), ((0, -1), '#DFF3EA')]: ax.add_patch(plt.Rectangle((x0, y0), 1, 1, color=c, lw=0))
ax.annotate('', xy=(1.06, 0), xytext=(-1, 0), arrowprops=dict(arrowstyle='-|>', lw=2, color='#0B2E63')); ax.annotate('', xy=(0, 1.06), xytext=(0, -1), arrowprops=dict(arrowstyle='-|>', lw=2, color='#0B2E63'))
for n, (x, y) in POS.items():
    ax.scatter(x, y, s=60, color='#0B2E63', edgecolor='white', zorder=5); ax.text(x + .06, y - (.1 if n == 'Neutral' else 0), n, va='center', fontweight='bold', color='#0B2E63')
ax.text(-1.03, 0, 'Negative', ha='right', va='center', fontweight='bold', color='#0B2E63'); ax.text(1.1, 0, 'Positive', va='center', fontweight='bold', color='#0B2E63')
ax.text(0, 1.12, 'High', ha='center', fontweight='bold', color='#0B2E63'); ax.text(0, -1.1, 'Low', ha='center', va='top', fontweight='bold', color='#0B2E63')
ax.text(1.1, -.12, 'Valence', fontsize=13, fontweight='bold', color='#0B2E63', va='top'); ax.text(0, 1.25, 'Arousal', ha='center', fontsize=13, fontweight='bold', color='#0B2E63')
ax.set_xlim(-1.4, 1.5); ax.set_ylim(-1.2, 1.35); ax.axis('off'); save(fig, 'fig4_valence_arousal.png')
