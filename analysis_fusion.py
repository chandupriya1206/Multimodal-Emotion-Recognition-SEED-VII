"""Numbers of Sections 3.1, 3.3 and 3.8 (participants, confidence) from the saved LOSO / unseen-clip predictions; no training.
  - late vs early fusion, early fusion vs eye only (window and clip accuracy; paired, bootstrap CI, Wilcoxon, Holm over the 3 planned tests)
  - per-participant complementarity (participants where one modality fails), two-model fusions
  - error overlap of the EEG and eye models (both right / only one / both wrong), Yule's Q, what late fusion does in each case
  - fusion-rule sensitivity (sum instead of product; EEG x eye without the early-fusion model)
  - which participants are recognised well: similarity of their emotion responses to the other participants (EEG, eye), valid
    eye-tracking samples, mean felt intensity; confidence of the fused probabilities"""
import json, numpy as np
from scipy.stats import wilcoxon, spearmanr
from ana_common import *
from exp_common import paired, holm, clip_outputs
D = load_index(); Y, VID, SUB = D['Y'], D['VID'], D['SUB']; X = np.load(XFILE)
md = ['# Fusion, error overlap, participants (auto-generated)', '']
for proto in ['loso', 'unseen']:
    Lp = model_preds(proto); A = {k: acc(Lp, k, Y) for k in ['eeg', 'eye', 'early', 'late']}
    C = {k: np.array([(clip_outputs(*o[k][::-1], Y, VID)['PV'].argmax(1) == clip_outputs(*o[k][::-1], Y, VID)['vy']).mean() * 100 for o in Lp]) for k in A}
    md += [f'## {proto}', ''] + [f'- {k}: window {A[k].mean():.2f} ± {A[k].std(ddof=1):.2f} %, clip {C[k].mean():.2f} %' for k in A]
    tests = [('late vs early fusion', 'late', 'early'), ('early fusion vs eye only', 'early', 'eye'), ('early fusion vs EEG only', 'early', 'eeg')]   # as step5
    res = [paired(A[a], A[b]) for _, a, b in tests]; H = holm([r[4] for r in res])
    for (lab, a, b), r, h in zip(tests, res, H):
        m, hw = tci(A[a] - A[b]); md.append(f'- {lab}: {r[0]:+.2f} points [95% CI (t) {m - hw:.1f}, {m + hw:.1f}], better for {r[3]}/20, Wilcoxon p = {r[4]:.2g}, Holm p = {h:.2g}')
    r = paired(A['late'], A['eye']); md.append(f'- late fusion vs eye only: {r[0]:+.2f} points, better for {r[3]}/20, Wilcoxon p = {r[4]:.2g}')
    dc = C['late'] - C['early']; md.append(f'- clip level, late vs early: {dc.mean():+.2f} points ({(dc > 0).sum()} better, {(dc == 0).sum()} equal, {(dc < 0).sum()} worse; p = {wilcoxon(dc).pvalue:.2g})')
    md.append(f'- EEG vs eye: p = {wilcoxon(A["eeg"], A["eye"]).pvalue:.2g}')
    md.append('')
Lp = model_preds('loso'); A = {k: acc(Lp, k, Y) for k in ['eeg', 'eye', 'early', 'late']}
md += ['## Complementarity (LOSO)', '']
for i in np.argsort(A['eeg'])[:2]: md.append(f'- participant {i + 1}: EEG {A["eeg"][i]:.1f}%, eye {A["eye"][i]:.1f}%, late fusion {A["late"][i]:.1f}%')
i = np.argmin(A['eye']); md.append(f'- participant {i + 1}: eye {A["eye"][i]:.1f}%, EEG {A["eeg"][i]:.1f}%, late fusion {A["late"][i]:.1f}%')
for lab, ks in [('early x eye', ['early', 'eye']), ('early x EEG', ['early', 'eeg']), ('EEG x eye (no early model)', ['eeg', 'eye'])]:
    a = np.array([(late(*(o[k][1] for k in ks)).argmax(1) == Y[o['early'][0]]).mean() * 100 for o in Lp]); md.append(f'- fusing {lab}: {a.mean():.2f}%')
s = np.array([(sum(o[k][1] for k in ['early', 'eeg', 'eye']).argmax(1) == Y[o['early'][0]]).mean() * 100 for o in Lp])
md.append(f'- sum (average) instead of product of the 3 models: {s.mean():.2f}% (vs {A["late"].mean():.2f}%, p = {wilcoxon(s, A["late"]).pvalue:.2g})')
Up = model_preds('unseen'); su = np.array([(sum(o[k][1] for k in ['early', 'eeg', 'eye']).argmax(1) == Y[o['early'][0]]).mean() * 100 for o in Up])
ge = np.array([(late(o['eeg'][1], o['eye'][1]).argmax(1) == Y[o['early'][0]]).mean() * 100 for o in Up]); al = acc(Up, 'late', Y)
md.append(f'- unseen clips: sum {su.mean():.2f}% (vs {al.mean():.2f}%, p = {wilcoxon(su, al).pvalue:.2g}); EEG x eye {ge.mean():.2f}%')
te = np.concatenate([o['early'][0] for o in Lp]); yt = Y[te]
ok = {k: np.concatenate([o[k][1].argmax(1) for o in Lp]) == yt for k in ['eeg', 'eye', 'late']}; g, e = ok['eeg'], ok['eye']
n11, n00, n10, n01 = (g & e).sum(), (~g & ~e).sum(), (g & ~e).sum(), (~g & e).sum(); Q = (n11 * n00 - n10 * n01) / (n11 * n00 + n10 * n01)
r, p = spearmanr(A['eeg'], A['eye'])
md += ['', '## Error overlap of the EEG and eye models (LOSO, pooled windows)', '',
       f'- both right {(g & e).mean() * 100:.1f}%, only EEG {(g & ~e).mean() * 100:.1f}%, only eye {(~g & e).mean() * 100:.1f}%, both wrong {(~g & ~e).mean() * 100:.1f}%; Yule Q = {Q:.2f}',
       f'- EEG vs eye accuracy across participants: Spearman r = {r:.2f} (p = {p:.2f})',
       f'- late fusion correct where only EEG was right: {ok["late"][g & ~e].mean() * 100:.0f}%; only eye right: {ok["late"][~g & e].mean() * 100:.0f}%; both wrong: {ok["late"][~g & ~e].mean() * 100:.0f}%']
PL = np.concatenate([o['late'][1] for o in Lp]); conf = PL.max(1); q = np.quantile(conf, .5)
pc = np.array([(o['late'][1][VID[o['late'][0]] == v].mean(0).max(), o['late'][1][VID[o['late'][0]] == v].mean(0).argmax() == Y[o['late'][0]][VID[o['late'][0]] == v][0])
               for o in Lp for v in np.unique(VID[o['late'][0]])]); qc = np.quantile(pc[:, 0], .5)
md += ['', '## Confidence (late fusion, LOSO)', '', f'- mean fused probability of the predicted class {conf.mean() * 100:.1f}% vs accuracy {ok["late"].mean() * 100:.1f}%',
       f'- the 50% of windows with the highest fused probability: accuracy {ok["late"][conf >= q].mean() * 100:.1f}%',
       f'- clips: more confident half {pc[pc[:, 0] >= qc, 1].mean() * 100:.1f}% vs less confident half {pc[pc[:, 0] < qc, 1].mean() * 100:.1f}%']
ER = np.load(EYERAW)['eyeraw'].astype(float); EYEN = json.load(open(XFILE[:-4] + '_names.json'))[620:640]; vfi = EYEN.index('eyeraw|valid_frac')
prof = np.array([[X[(SUB == s) & (Y == k)].mean(0) for k in range(7)] for s in SUBJECTS]); prof = prof - prof.mean(1, keepdims=True)
INT = D['cont'].astype(float).copy(); INT[Y == 2] = np.nan
md += ['', '## Which participants are recognised well? (late fusion accuracy, LOSO; Spearman over 20 participants)', '']
for nm, cols in [('eye responses', slice(620, 652)), ('EEG responses', slice(0, 620))]:
    t2 = np.array([np.corrcoef(prof[i][:, cols].ravel(), prof[[j for j in range(20) if j != i]][:, :, cols].mean(0).ravel())[0, 1] for i in range(20)])
    r, p = spearmanr(t2, A['late']); md.append(f'- similarity of a participant\'s emotion-specific {nm} to the other 19: r = {r:.2f} (p = {p:.2g})')
for nm, v in [('share of valid eye-tracking samples', np.array([np.nanmean(ER[SUB == s, vfi]) for s in SUBJECTS])), ('mean felt intensity', np.array([np.nanmean(INT[SUB == s]) for s in SUBJECTS]))]:
    r, p = spearmanr(v, A['late']); md.append(f'- {nm}: r = {r:.2f} (p = {p:.2g})')
write('FUSION_AND_PARTICIPANTS.md', md)
