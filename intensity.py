"""Section 3.8 - felt intensity and recognition (late fusion unless stated; LOSO; neutral clips have no rating and are excluded):
Figure 9 (a-d), Figure S1 and the numbers in the text. Intensity = the continuous rating of each 4-s window (index 'cont').
(a) clips ranked by mean intensity within each participant, split into thirds (24 clips each); mean window accuracy of the clips per third
(b) windows ranked by intensity within each participant (emotions pooled), thirds; window accuracy, late fusion / EEG / eye; Holm over 3
(c) outcome of all windows per true group (negative / neutral / happy-surprise): correct, or the group of the wrong prediction; mean over participants
(d) recall per emotion in the lowest and highest third (windows ranked within participant x emotion); Holm over 6 emotions
S2a: within each participant-clip pair (>= 8 windows, varying rating and probability), Spearman rho between rating and the fused probability
of the true emotion; Fisher-z mean over clips per participant; control = rating trace of another clip of the same participant (100 draws);
time-controlled = partial Spearman removing the window position. S2b: among eligible clips whose mean probability of the true emotion lies between 0.3 and 0.7 (so that changes are visible), the one
whose rho is closest to the group mean.
Error bars and CIs: t-based over the 20 participants; paired Wilcoxon tests."""
import numpy as np, pandas as pd
from scipy.stats import t as tdist, wilcoxon, spearmanr, rankdata
from ana_common import *
D = load_index(); y, s, v = D['Y'], D['SUB'], D['VID']; N = len(y); L = model_preds('loso')
I = D['cont'].astype(float).copy(); I[y == 2] = np.nan
P = {k: np.full((N, 7), np.nan) for k in ['late', 'eeg', 'eye']}
for o in L:
    for k in P: te, p_ = o[k]; P[k][te] = p_
pr = {k: P[k].argmax(1) for k in P}; ci = lambda x: (np.mean(x), tdist.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)))
def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); run = 0
    for k, i in enumerate(o): run = max(run, (len(p) - k) * p[i]); a[i] = min(1, run)
    return a
st = lambda p: '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'
first = np.r_[True, (s[1:] != s[:-1]) | (v[1:] != v[:-1])]; ST = np.where(first)[0]; EN = np.r_[ST[1:], N]
C = pd.DataFrame([dict(participant=s[a], clip=v[a], emotion=y[a], mean_intensity=I[a:b].mean(), acc=(pr['late'][a:b] == y[a:b]).mean()) for a, b in zip(ST, EN) if y[a] != 2])
W = pd.DataFrame(dict(participant=s, y=y, intensity=I, **{f'ok_{k}': pr[k] == y for k in P}, pred=pr['late'])); W = W[W.y != 2].copy()
W['third'] = W.groupby('participant').intensity.transform(lambda x: pd.qcut(x.rank(method='first'), 3, labels=False))
W['third_emo'] = W.groupby(['participant', 'y']).intensity.transform(lambda x: pd.qcut(x.rank(method='first'), 3, labels=False))
md = ['# Felt intensity (auto-generated)', '']
C['third'] = C.groupby('participant').mean_intensity.transform(lambda x: pd.qcut(x.rank(method='first'), 3, labels=False))
TA = C.groupby(['participant', 'third']).acc.mean().unstack() * 100; pa = wilcoxon(TA[2], TA[0]).pvalue
md.append(f'(a) clip thirds: ' + ', '.join(f'{TA[q].mean():.1f}' for q in range(3)) + f' %; highest - lowest {(TA[2] - TA[0]).mean():+.1f}, better for {(TA[2] > TA[0]).sum()}/20, p = {pa:.3f}')
LO, HI, PS, rows = [], [], [], []
for k, nm in [('late', 'Late fusion'), ('eeg', 'EEG'), ('eye', 'Eye')]:
    S3 = W.groupby(['participant', 'third'])[f'ok_{k}'].mean().unstack() * 100; LO.append(ci(S3[0])); HI.append(ci(S3[2])); PS.append(wilcoxon(S3[2], S3[0]).pvalue); rows.append(nm)
HB = holm(PS); md += [f'(b) {nm}: {l[0]:.1f} -> {h[0]:.1f} % (Holm p = {hp:.3f})' for nm, l, h, hp in zip(rows, LO, HI, HB)]
grp = lambda k: np.where(np.isin(k, NEG), 'neg', np.where(np.isin(k, [0, 1]), 'pos', 'neu'))
G = pd.DataFrame(dict(participant=s, tg=grp(y), pg=grp(pr['late']), ok=pr['late'] == y)); G['cat'] = np.where(G.ok, 'correct', np.where(G.pg == 'neg', 'to_neg', np.where(G.pg == 'neu', 'to_neu', 'to_pos')))
R = G.groupby(['participant', 'tg']).cat.value_counts(normalize=True).unstack(fill_value=0).groupby('tg').mean() * 100
md.append('(c) ' + '; '.join(f'{g}: ' + ', '.join(f'{c} {R.loc[g, c]:.1f}' for c in R.columns) for g in R.index))
Wn = W[np.isin(W.y, NEG)].copy(); Wn['to_neg'] = (~Wn.ok_late) & np.isin(Wn.pred, NEG); TN = Wn.groupby(['participant', 'third_emo']).to_neg.mean().unstack() * 100
md.append(f'    negative windows assigned to another negative emotion: lowest third {TN[0].mean():.1f}%, highest {TN[2].mean():.1f}% (p = {wilcoxon(TN[0], TN[2]).pvalue:.2f})')
ks = [0, 1, 3, 4, 5, 6]; res, ps = [], []
for k in ks:
    S3 = W[W.y == k].groupby(['participant', 'third_emo']).ok_late.mean().unstack() * 100; res.append((ci(S3[0]), ci(S3[2]))); ps.append(wilcoxon(S3[2], S3[0]).pvalue)
hd = holm(ps); md += [f'(d) {EMO[k]}: {l[0]:.1f} -> {h[0]:.1f} ({h[0] - l[0]:+.1f}), Holm p = {q:.3f}' for k, (l, h), q in zip(ks, res, hd)]
# ---------------- Figure 9 ----------------
style(7); C0, C1 = '#A9C8E6', '#0B5FA5'; EK = dict(ecolor='#333', elinewidth=.7, capsize=2)
def bracket(a, x0, x1, yy, txt, h=1.5): a.plot([x0, x0, x1, x1], [yy, yy + h, yy + h, yy], color='k', lw=.6); a.text((x0 + x1) / 2, yy + h + .5, txt, ha='center', va='bottom', fontsize=7)
f = plt.figure(figsize=(7.2, 5.0)); gs = f.add_gridspec(2, 2, hspace=.62, wspace=.3, width_ratios=[.75, 1.25]); lab = lambda a, c_, x: a.text(x, 1.04, c_, transform=a.transAxes, fontsize=10, fontweight='bold', va='bottom')
a = f.add_subplot(gs[0, 0]); mu = [ci(TA[q]) for q in range(3)]; a.bar(range(3), [m for m, h in mu], .62, yerr=[h for m, h in mu], color=[C0, '#6FA3D3', C1], error_kw=EK)
for i, (m, h) in enumerate(mu): a.text(i, 4, f'{m:.1f}', ha='center', fontsize=7, color='white' if i else '#1E2433')
bracket(a, 0, 2, 84, st(pa)); a.set_xticks(range(3)); a.set_xticklabels(['Lowest', 'Middle', 'Highest']); a.set_xlabel('Clip intensity third (within participant)'); a.set_ylabel('Window accuracy (%)'); a.set_ylim(0, 95); lab(a, 'a', -.28)
a = f.add_subplot(gs[0, 1]); x = np.arange(3); w = .36
a.bar(x - w / 2, [m for m, h in LO], w, yerr=[h for m, h in LO], color=C0, error_kw=EK, label='Lowest intensity third'); a.bar(x + w / 2, [m for m, h in HI], w, yerr=[h for m, h in HI], color=C1, error_kw=EK, label='Highest intensity third')
for k in range(3): bracket(a, k - w / 2, k + w / 2, max(sum(LO[k]), sum(HI[k])) + 2, f'{HI[k][0] - LO[k][0]:+.1f} ' + (st(HB[k]) if HB[k] < .05 else 'n.s.'))
a.set_xticks(x); a.set_xticklabels(rows); a.set_xlabel('Input'); a.set_ylabel('Window accuracy (%)'); a.set_ylim(0, 100); a.legend(fontsize=6.5, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.12)); lab(a, 'b', -.12)
a = f.add_subplot(gs[1, 0]); GG = [('neg', 'Negative'), ('neu', 'Neutral'), ('pos', 'Happy /\nSurprise')]
cats = [('correct', 'Correct', '#009E73'), ('to_neg', 'Wrong: negative emotion', '#CC79A7'), ('to_neu', 'Wrong: Neutral', '#999999'), ('to_pos', 'Wrong: Happy / Surprise', '#E69F00')]
for i, (k, nm) in enumerate(GG):
    b = 0
    for c, cn, cc in cats:
        val = R.loc[k, c] if c in R.columns else 0; a.bar(i, val, .62, bottom=b, color=cc, edgecolor='white', lw=.6, label=cn if i == 0 else None)
        if val >= 6: a.text(i, b + val / 2, f'{val:.0f}', ha='center', va='center', fontsize=6.5, color='white')
        b += val
a.set_xticks(range(3)); a.set_xticklabels([n for _, n in GG]); a.set_xlabel('True group'); a.set_ylabel('Windows (%)'); a.set_ylim(0, 100)
a.legend(fontsize=6, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.3), handlelength=1, columnspacing=.8); lab(a, 'c', -.28)
a = f.add_subplot(gs[1, 1]); x = np.arange(6)
for i, ((l, lh), (h, hh)) in enumerate(res):
    a.bar(i - w / 2, l, w, yerr=lh, color=C0, error_kw=EK, label='Lowest intensity third' if i == 0 else None); a.bar(i + w / 2, h, w, yerr=hh, color=C1, error_kw=EK, label='Highest intensity third' if i == 0 else None)
    bracket(a, i - w / 2, i + w / 2, max(l + lh, h + hh) + 2, st(hd[i]))
a.set_xticks(x); a.set_xticklabels([EMO[k] for k in ks], fontsize=6.5); a.set_xlabel('True emotion'); a.set_ylabel('Recall (%)'); a.set_ylim(0, 105); a.legend(fontsize=6.5, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.12)); lab(a, 'd', -.12)
save(f, 'fig9_intensity.png')
# ---------------- Figure S1 ----------------
pt = P['late'][np.arange(N), y]; fz = lambda x: np.tanh(np.nanmean(np.arctanh(np.clip(x, -.999, .999))))
def partial(a_, b_, c_):
    a_, b_, c_ = rankdata(a_), rankdata(b_), rankdata(c_); ra = a_ - np.polyval(np.polyfit(c_, a_, 1), c_); rb = b_ - np.polyval(np.polyfit(c_, b_, 1), c_); return np.corrcoef(ra, rb)[0, 1]
segs = []
for a_, b_ in zip(ST, EN):
    if y[a_] == 2 or b_ - a_ < 8: continue
    ii, pp = I[a_:b_], pt[a_:b_]
    if np.std(ii) > 0 and np.std(pp) > 1e-6: segs.append(dict(participant=s[a_], clip=v[a_], a=a_, b=b_, rho=spearmanr(ii, pp)[0], rho_t=partial(ii, pp, np.arange(b_ - a_))))
S = pd.DataFrame(segs); real = S.groupby('participant').rho.apply(fz); part = S.groupby('participant').rho_t.apply(fz)
bysub = {}
for a_, b_ in zip(ST, EN):
    if y[a_] != 2 and b_ - a_ >= 8: bysub.setdefault(s[a_], []).append((a_, b_))
rng = np.random.default_rng(0); null = np.zeros((100, 20))
for it in range(100):
    for si, (sub, cl) in enumerate(sorted(bysub.items())):
        rr = []
        for a_, b_ in cl:
            a2, b2 = cl[rng.integers(len(cl))]
            while (a2, b2) == (a_, b_): a2, b2 = cl[rng.integers(len(cl))]
            Ln = b_ - a_; x2 = np.interp((np.arange(Ln) + .5) / Ln * (b2 - a2) - .5, np.arange(b2 - a2), I[a2:b2])
            if np.std(x2) > 0 and np.std(pt[a_:b_]) > 1e-6: rr.append(spearmanr(x2, pt[a_:b_])[0])
        null[it, si] = fz(rr)
shuf = pd.Series(null.mean(0), index=sorted(bysub)); T = pd.DataFrame(dict(real=real, shuffled=shuf, time_controlled=part))
for nm in T: m, h = ci(T[nm]); md.append(f'S2a {nm}: {m:+.3f} [{m - h:+.3f}, {m + h:+.3f}]')
md.append(f'S2a participant-clip pairs used: {len(S)}; real vs other clip\'s trace: Wilcoxon p = {wilcoxon(T.real, T.shuffled).pvalue:.2f}')
S['pmean'] = [pt[int(a_):int(b_)].mean() for a_, b_ in zip(S.a, S.b)]; E_ = S[(S.pmean > .3) & (S.pmean < .7)]                     # unsaturated clips only
ex = E_.iloc[np.argmin(np.abs(E_.rho - T.real.mean()))]; ex_a, ex_b = int(ex.a), int(ex.b); r = np.arange(ex_a, ex_b); md.append(f'S2b example: participant {int(ex['participant'])}, clip {int(ex['clip'])} ({EMO[y[ex_a]]}), rho {ex.rho:+.3f}')
f = plt.figure(figsize=(7.2, 2.9)); gs = f.add_gridspec(1, 2, wspace=.42, width_ratios=[.85, 2]); a = f.add_subplot(gs[0, 0])
for i, (nm, vals, colr) in enumerate([('Real\ntrace', T.real, '#0B5FA5'), ("Other clip's\ntrace", T.shuffled, '#BBBBBB'), ('Time\ncontrolled', T.time_controlled, '#6FA3D3')]):
    m, h = ci(vals); a.bar(i, m, .6, yerr=h, color=colr, error_kw=EK); a.text(i, m + h + .008, f'{m:+.3f}', ha='center', fontsize=6.5)
a.axhline(0, color='#555', lw=.6); a.set_xticks(range(3)); a.set_xticklabels(['Real\ntrace', "Other clip's\ntrace", 'Time\ncontrolled'], fontsize=6.5)
a.set_ylabel('Within-clip correlation (ρ)\nintensity vs P(true emotion)'); lab(a, 'a', -.42)
sub = gs[0, 1].subgridspec(2, 1, hspace=.12); xx = np.arange(1, len(r) + 1); k_ = y[ex_a]
e1 = f.add_subplot(sub[0]); e1.step(xx, I[r], where='mid', color='#333', lw=1.2); e1.fill_between(xx, I[r], step='mid', color='#999', alpha=.18, lw=0)
e1.set_ylabel('Intensity'); e1.set_ylim(0, 100); e1.set_xlim(.5, len(r) + .5); e1.tick_params(labelbottom=False); lab(e1, 'b', -.13)
e2 = f.add_subplot(sub[1], sharex=e1); e2.plot(xx, P['late'][r, k_], 'o-', ms=2.3, lw=1.1, color=EC[k_], label=f'P({EMO[k_]}), true emotion')
alt = np.argsort(-np.nanmean(P['late'][r], 0)); alt = alt[alt != k_][0]; e2.plot(xx, P['late'][r, alt], 's-', ms=2, lw=1, color=EC[alt], label=f'P({EMO[alt]})')
e2.set_ylim(0, 1); e2.set_ylabel('Probability'); e2.set_xlabel('Window (4 s each)'); e2.legend(fontsize=6.5, ncol=2, loc='upper left')
save(f, 'figS1_within_clip.png'); write('INTENSITY.md', md)
