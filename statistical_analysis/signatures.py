"""Section 3.7 - emotion signatures: Figure 6 (scalp maps of DE in five bands), Figure 7 (scalp maps of the other five EEG measures),
Figure 8 (eye features per emotion), Table S1 (three strongest EEG and eye features per emotion) and the numbers in the text.
Effect of emotion k on feature j: for each participant, mean of the feature in emotion k minus the mean over the other six emotions
(features from X.npy: after normalisation and smoothing). t = mean of the 20 effects / standard error (one-sample t, 19 df).
Bonferroni over the 620 EEG features (or 32 eye features) of the emotion. Figure 8 uses the same statistic and test for all 32 eye
features. The pupil numbers in the text use the raw pupil diameter before smoothing (eyeraw.npz), z-scored within participant."""
import json, numpy as np, mne
from scipy import stats
from scipy.stats import wilcoxon, friedmanchisquare
from ana_common import *
D = load_index(); Y, SUB = D['Y'], D['SUB']; X = np.load(XFILE).astype(np.float64); NM = json.load(open(XFILE[:-4] + '_names.json')); col = {n: i for i, n in enumerate(NM)}
def effects(A):
    E = np.zeros((20, 7, A.shape[1]))
    for i, s in enumerate(SUBJECTS):
        m = SUB == s; mk = np.array([np.nanmean(A[m][Y[m] == k], 0) for k in range(7)])
        for k in range(7): E[i, k] = mk[k] - np.delete(mk, k, 0).mean(0)
    mu = E.mean(0); t = mu / (E.std(0, ddof=1) / np.sqrt(20)); return E, mu, t, 2 * stats.t.sf(np.abs(t), 19)
E, mu, t, p = effects(X); pb = np.c_[np.minimum(p[:, :620] * 620, 1), np.minimum(p[:, 620:] * 32, 1)]; agree = (np.sign(E) == np.sign(mu)).sum(0)
# ---------------- scalp maps ----------------
locs = [l.split() for l in open(LOCS) if l.strip()]; CH = [l[3] for l in locs]
th = np.deg2rad([float(l[1]) for l in locs]); rr = np.array([float(l[2]) for l in locs]); pos = np.c_[rr * np.sin(th), rr * np.cos(th)] * 0.095 / 0.5
MEAS = [('DE_delta', 'DE δ (1–4 Hz)'), ('DE_theta', 'DE θ (4–8 Hz)'), ('DE_alpha', 'DE α (8–14 Hz)'), ('DE_beta', 'DE β (14–31 Hz)'), ('DE_gamma', 'DE γ (31–49 Hz)'),
        ('relpow_theta', 'Relative θ power'), ('relpow_alpha', 'Relative α power'), ('periodic_alpha', 'Periodic α (above 1/f)'),
        ('permutation_entropy', 'Permutation entropy'), ('higuchi_fd', 'Higuchi FD')]
cols = lambda m: [col[f'{m}|{c}'] for c in CH]; style(9)
def panel(meas, fn, vmax=8):
    fig, axs = plt.subplots(7, len(meas), figsize=(1.55 * len(meas) + 1.0, 11.0))
    for c, (m, lab) in enumerate(meas):
        cc = cols(m)
        for k in range(7):
            im, _ = mne.viz.plot_topomap(t[k, cc], pos, axes=axs[k, c], show=False, cmap='RdBu_r', vlim=(-vmax, vmax), contours=0, sensors=False, sphere=(0, 0, 0, 0.095), extrapolate='head')
            sig = pb[k, cc] < .05; axs[k, c].scatter(pos[sig, 0], pos[sig, 1], s=3, c='k', lw=0)
            if c == 0: axs[k, c].set_ylabel(EMO[k], fontsize=10, fontweight='bold', rotation=0, ha='right', va='center', labelpad=8, color=EC[k] if k != 2 else '#555')
            if k == 0: axs[k, c].set_title(lab, fontsize=9)
    cb = fig.colorbar(im, ax=axs, shrink=.4, location='bottom', pad=.02, aspect=30)
    cb.set_label('t (emotion vs the other six, 20 participants); dots: Bonferroni p < 0.05 over 620 EEG features'); save(fig, fn)
panel(MEAS[:5], 'fig6_scalp_DE.png'); panel(MEAS[5:], 'fig7_scalp_other.png')
md = ['# Emotion signatures (auto-generated)', '', 'Channel-emotion effects significant after Bonferroni (over 620 EEG features per emotion):', '',
      '| Measure | ' + ' | '.join(EMO) + ' | Total |', '|' + '---|' * 9]
for m, lab in MEAS:
    n = [(pb[k, cols(m)] < .05).sum() for k in range(7)]; md.append(f'| {lab} | ' + ' | '.join(map(str, n)) + f' | {sum(n)} |')
md += ['', 'Significant features per emotion (EEG of 620 / eye of 32): ' + ', '.join(f'{EMO[k]} {(pb[k, :620] < .05).sum()} / {(pb[k, 620:] < .05).sum()}' for k in range(7))]
# ---------------- Table S1 ----------------
EYEP = {'pupil_mean': 'Pupil diameter', 'pupil_sd': 'Pupil variability', 'pupil_slope': 'Pupil change rate', 'pupil_rel': 'Pupil change since clip start',
        'pupil_lr_diff': 'Pupil L-R difference', 'valid_frac': 'Valid samples', 'blink_n': 'Blink count', 'blink_dur': 'Blink duration',
        'gaze_x': 'Gaze horizontal position', 'gaze_y': 'Gaze vertical position', 'gaze_dispersion': 'Gaze dispersion', 'gaze_speed': 'Gaze speed',
        'gaze_path': 'Gaze path length', 'fix_n': 'Fixation count', 'fix_dur_mean': 'Fixation duration', 'fix_dur_max': 'Longest fixation',
        'sacc_n': 'Saccade count', 'sacc_amp': 'Saccade amplitude', 'fix_spread': 'Fixation spread', 'eye_dist': 'Eye-screen distance'}
OFF = SUPPLIED_EYE                                                # config.py
GR = {'delta': 'δ', 'theta': 'θ', 'alpha': 'α', 'beta': 'β', 'gamma': 'γ'}
def pretty(n):
    m, c = n.split('|')
    if m.startswith('DE_'): return f'DE {GR[m[3:]]} {c}'
    if m == 'eyeraw': return EYEP[c]
    if m == 'eye_official': return OFF[int(c[1:])] + ' (supplied)'
    return {'relpow_theta': 'Rel. θ', 'relpow_alpha': 'Rel. α', 'permutation_entropy': 'Perm. entropy', 'higuchi_fd': 'Higuchi FD', 'periodic_alpha': 'Periodic α'}[m] + ' ' + c
SUP = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')
def fe(v):
    if v >= .001: return f'{v:.3f}'
    m, e = f'{v:.1e}'.split('e'); return f'{m} × 10⁻' + str(int(e[1:])).translate(SUP)
S1 = ['', '# Table S1 - three strongest EEG and eye features per emotion', '', '| Emotion | Modality | Feature | Effect (SD) | t(19) | p | p (Bonferroni) | Participants |', '|---|---|---|---|---|---|---|---|']; nag = []
for k in range(7):
    for lo, hi, modl in [(0, 620, 'EEG'), (620, 652, 'Eye')]:
        for j in np.arange(lo, hi)[np.argsort(-np.abs(t[k, lo:hi]))[:3]]:
            S1.append(f'| {EMO[k]} | {modl} | {pretty(NM[j])} | {mu[k, j]:+.2f} | {t[k, j]:.2f} | {fe(p[k, j])} | {fe(pb[k, j])} | {agree[k, j]}/20 |'); nag.append(agree[k, j])
S1.append(f'\nFeatures with the same direction in at least 18 of 20 participants: {sum(a >= 18 for a in nag)} of {len(nag)}')
# ---------------- Figure 8 and eye physiology ----------------
ER = np.load(EYERAW)['eyeraw'].astype(float); EYEN = [n.split('|')[1] for n in NM[620:640]]
keep = ['pupil_mean', 'pupil_sd', 'blink_n', 'fix_dur_mean', 'fix_n', 'sacc_n', 'sacc_amp', 'gaze_dispersion', 'gaze_speed', 'gaze_y', 'gaze_x']
Z = np.zeros((len(Y), len(keep)))
for i, n in enumerate(keep):
    v = ER[:, EYEN.index(n)]
    for s in SUBJECTS: m = SUB == s; Z[m, i] = (v[m] - np.nanmean(v[m])) / (np.nanstd(v[m]) + 1e-9)
Ez, emu, et, _ = effects(Z)
# Figure 8: the same statistic and test as the scalp maps - all 32 eye features from X.npy (after normalisation and smoothing),
# colour = t (emotion vs the other six, 20 participants), * = Bonferroni p < 0.05 over the 32 eye features. Rows grouped by type.
GROUPS = [(k.capitalize(), v) for k, v in EYE_TYPES.items()]          # config.py
ecol = {n.split('|')[1]: 620 + i for i, n in enumerate(NM[620:652])}
rows = [ecol[n] for _, g in GROUPS for n in g]; assert sorted(rows) == list(range(620, 652)), 'every eye feature must appear once'
T7, S7 = t[:, rows].T, pb[:, rows].T < .05
fig, ax = plt.subplots(figsize=(6.6, 9.2)); im = ax.imshow(T7, cmap='RdBu_r', vmin=-12, vmax=12, aspect='auto')
for i in range(T7.shape[0]):
    for k in range(7):
        if S7[i, k]: ax.text(k, i, '*', ha='center', va='center', fontsize=10, color='white' if abs(T7[i, k]) > 7 else '#222')
y = 0
for g, names in GROUPS:
    y += len(names)
    if y < len(rows): ax.axhline(y - .5, color='white', lw=2)
ax.set_xticks(range(7)); ax.set_xticklabels(EMO); ax.set_yticks(range(len(rows))); ax.set_yticklabels([pretty(NM[j]) for j in rows], fontsize=8)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, shrink=.5, location='bottom', pad=.06, aspect=30, extend='both')
cb.set_label('t (emotion vs the other six, 20 participants); *: Bonferroni p < 0.05 over 32 eye features')
fig.tight_layout(); save(fig, 'fig8_eye_heatmap.png')
md += ['', f'Figure 8: eye features significant after Bonferroni (of 32): ' + ', '.join(f'{EMO[k]} {S7[:, k].sum()}' for k in range(7)) + f'; max |t| = {np.abs(T7).max():.1f}']
pm = np.array([[np.nanmean(Z[(SUB == s) & (Y == k), 0]) for k in range(7)] for s in SUBJECTS])
md += ['', f'Pupil: Fear {emu[5, 0]:+.2f} SD, Neutral {emu[2, 0]:+.2f} SD; Fear larger than Sad for {(pm[:, 5] > pm[:, 3]).sum()}/20 (Wilcoxon p = {wilcoxon(pm[:, 5], pm[:, 3]).pvalue:.2g})']
def ch(m, chans): return X[:, [col[f'{m}|{c}'] for c in chans]].mean(1)
pe = lambda v: np.array([[np.mean(v[(SUB == s) & (Y == k)]) for k in range(7)] for s in SUBJECTS])
for band in ['beta', 'gamma']:
    P_ = pe(ch(f'DE_{band}', ['FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8']))
    md.append(f'Lateral temporal {band}: Happy higher than the negative emotions for {(P_[:, 0] > P_[:, NEG].mean(1)).sum()}/20 (Wilcoxon p = {wilcoxon(P_[:, 0], P_[:, NEG].mean(1)).pvalue:.2g})')
faa = pe(ch('DE_alpha', ['F4', 'F8', 'AF4']) - ch('DE_alpha', ['F3', 'F7', 'AF3'])); md.append(f'Frontal alpha asymmetry (right - left DE alpha) across emotions: Friedman p = {friedmanchisquare(*faa.T).pvalue:.2g}')
write('SIGNATURES.md', md + S1)
