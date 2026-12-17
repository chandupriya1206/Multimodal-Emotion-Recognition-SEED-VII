"""Step 2 - 20 raw eye-movement features per 4-s window from the Tobii .tsv exports (label-free), then aligned with the index rows.
Clip segments: contiguous runs of the same 'Presented Media name' (> 20 s), matched in time order to the 20 EEG clips of the session by
dynamic programming on their durations (log: logs/step2_eye_segments.txt). Window w of a clip = [clip start + 4w, +4 s).
Features: pupil_mean, pupil_sd, pupil_slope, pupil_rel (vs. the clip's first window), pupil_lr_diff, valid_frac, blink_n, blink_dur,
gaze_x, gaze_y, gaze_dispersion, gaze_speed, gaze_path, fix_n, fix_dur_mean, fix_dur_max, sacc_n, sacc_amp, fix_spread, eye_dist.
Matching assumes the eye segment is about 6 s longer than the EEG clip; window 0 starts at the media start.
Validity columns are first converted to numbers. If the left validity column has object dtype and no numeric values, text labels
are mapped to 0 (valid) or 4 (otherwise). Pupil values with validity > 1 or non-positive diameter are masked; missing values are also retained.
This documents the existing implementation, not a change to feature extraction. The text fallback depends on pandas dtype.
Clips without usable eye data stay NaN here (filled with the participant mean in step 3).
-> cache/eye_features/<recording>.npz, then cache/eyeraw.npz (N x 20, aligned with cache/index.npz)."""
import os, re, sys, time, traceback, numpy as np, pandas as pd
from config import *
JOBS = int(os.environ.get('SEED7_JOBS', 3))
FEATS = ['pupil_mean', 'pupil_sd', 'pupil_slope', 'pupil_rel', 'pupil_lr_diff', 'valid_frac', 'blink_n', 'blink_dur', 'gaze_x', 'gaze_y',
         'gaze_dispersion', 'gaze_speed', 'gaze_path', 'fix_n', 'fix_dur_mean', 'fix_dur_max', 'sacc_n', 'sacc_amp', 'fix_spread', 'eye_dist']
COLS = ['Recording timestamp', 'Presented Media name', 'Pupil diameter left', 'Pupil diameter right', 'Validity left', 'Validity right',
        'Gaze point X (MCSnorm)', 'Gaze point Y (MCSnorm)', 'Eye movement type', 'Gaze event duration', 'Eye movement type index',
        'Fixation point X (MCSnorm)', 'Fixation point Y (MCSnorm)', 'Eye position left Z (DACSmm)', 'Eye position right Z (DACSmm)']
_d = np.load(INDEX); _S, _V = _d['subj'].astype(int), _d['vid'].astype(int); del _d
def eeg_len(subj, vid): return 4.0 * ((_S == subj) & (_V == vid)).sum()       # clip length (s) = 4 s x index windows (official files)
def match(durs, target, skip_target=60.):
    """Align eye segments to the 20 EEG clips in time order (DP, like sequence alignment): a segment can be matched or
    ignored (extra recording piece); an EEG clip can be left without eye data (cost skip_target). Returns list of
    (segment index or None) per EEG clip."""
    K, M = len(durs), len(target); C = np.full((K + 1, M + 1), np.inf); C[0, 0] = 0; B = np.zeros((K + 1, M + 1), int)
    for i in range(K + 1):
        for j in range(M + 1):
            if i == 0 and j == 0: continue
            best, b = np.inf, 0
            if i > 0 and C[i - 1, j] < best: best, b = C[i - 1, j], 1                                        # ignore segment
            if j > 0 and C[i, j - 1] + skip_target < best: best, b = C[i, j - 1] + skip_target, 2           # clip w/o eye data
            if i > 0 and j > 0:
                c = C[i - 1, j - 1] + min(abs(durs[i - 1] - target[j - 1] - 6), 200)
                if c < best: best, b = c, 3
            C[i, j], B[i, j] = best, b
    out, i, j = [None] * M, K, M
    while i > 0 or j > 0:
        b = B[i, j]
        if b == 3: out[j - 1] = i - 1; i -= 1; j -= 1
        elif b == 1: i -= 1
        else: j -= 1
    return out
num = lambda s: np.array(pd.to_numeric(s.astype(str).str.replace(',', '.', regex=False), errors='coerce'), dtype=float, copy=True)

def segments(media, t):
    m = media.fillna('').to_numpy(str); ch = np.r_[0, np.where(m[1:] != m[:-1])[0] + 1, len(m)]; segs = []
    for a, b in zip(ch[:-1], ch[1:]):
        if m[a] and t[b - 1] - t[a] > 20: segs.append((a, b, m[a], t[b - 1] - t[a]))
    return segs

def window_feats(t, pl, pr, vl, vr, gx, gy, mt, gd, mi, fx, fy, ez):
    pup = np.nanmean(np.c_[pl, pr], 1); f = {}
    good = np.isfinite(pup)
    f['pupil_mean'] = np.nanmean(pup) if good.any() else np.nan; f['pupil_sd'] = np.nanstd(pup) if good.sum() > 2 else np.nan
    f['pupil_slope'] = np.polyfit(t[good] - t[good].mean(), pup[good], 1)[0] if good.sum() > 10 else np.nan
    f['pupil_lr_diff'] = np.nanmean(pl - pr) if np.isfinite(pl - pr).any() else np.nan
    f['valid_frac'] = np.isfinite(pup).mean() if len(pup) else np.nan
    inv = ~np.isfinite(pup); runs = np.diff(np.r_[0, inv.astype(int), 0]); st, en = np.where(runs == 1)[0], np.where(runs == -1)[0]
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.01; dur = (en - st) * dt; bl = (dur >= .08) & (dur <= .5)
    f['blink_n'] = bl.sum(); f['blink_dur'] = dur[bl].mean() if bl.any() else 0.
    g = np.isfinite(gx) & np.isfinite(gy)
    f['gaze_x'] = gx[g].mean() if g.any() else np.nan; f['gaze_y'] = gy[g].mean() if g.any() else np.nan
    f['gaze_dispersion'] = np.sqrt(gx[g].var() + gy[g].var()) if g.sum() > 2 else np.nan
    if g.sum() > 2:
        step = np.hypot(np.diff(gx[g]), np.diff(gy[g])); f['gaze_path'] = step.sum(); f['gaze_speed'] = step.sum() / max(t[g][-1] - t[g][0], 1e-3)
    else: f['gaze_path'] = f['gaze_speed'] = np.nan
    fixm = mt == 'Fixation'; idx = mi[fixm]; ids = np.unique(idx[np.isfinite(idx)])
    f['fix_n'] = len(ids)
    if len(ids):
        fd = np.array([np.nanmax(gd[fixm][idx == k]) for k in ids]); f['fix_dur_mean'] = np.nanmean(fd); f['fix_dur_max'] = np.nanmax(fd)
        px = np.array([np.nanmean(fx[fixm][idx == k]) for k in ids]); py = np.array([np.nanmean(fy[fixm][idx == k]) for k in ids])
        f['fix_spread'] = np.sqrt(np.nanvar(px) + np.nanvar(py)) if len(ids) > 1 else 0.
        f['sacc_amp'] = np.nanmean(np.hypot(np.diff(px), np.diff(py))) if len(ids) > 1 else np.nan
    else: f['fix_dur_mean'] = f['fix_dur_max'] = f['fix_spread'] = f['sacc_amp'] = np.nan
    sm = mt == 'Saccade'; f['sacc_n'] = len(np.unique(mi[sm][np.isfinite(mi[sm])]))
    f['eye_dist'] = np.nanmean(ez) if np.isfinite(ez).any() else np.nan
    f['pupil_rel'] = np.nan
    return f

def process(fn):
    s, _, sess = os.path.basename(fn)[:-4].split('_'); sess = int(sess)
    D = pd.read_csv(fn, sep='\t', usecols=lambda c: c in COLS, dtype=str, low_memory=False)
    t = num(D['Recording timestamp']); span = np.nanmax(t) - np.nanmin(t); t = t / (1e6 if span > 1e8 else 1e3)   # -> seconds
    segs = segments(D['Presented Media name'], t); info = [f'{os.path.basename(fn)}: {len(segs)} clip segments']
    info += [f'   {k+1:2d}  {name[:60]:60s} {dur:7.1f} s' for k, (a, b, name, dur) in enumerate(segs)]
    target = [eeg_len(int(s), (sess - 1) * 20 + k + 1) for k in range(20)]
    sel = match([g[3] for g in segs], target); keep = []
    for k, i in enumerate(sel):
        ok = i is not None and -4 <= segs[i][3] - target[k] <= 40
        keep.append(segs[i] if ok else None)
    info.append('   clip -> segment (eye minus EEG s): ' + ', '.join(f'{k+1}:' + (f'{sel[k]+1}({segs[sel[k]][3]-target[k]:+.0f})' if keep[k] else 'NONE') for k in range(20)))
    info.append(f'   {sum(x is not None for x in keep)}/20 clips with eye data')
    if not any(keep): return {}, info
    pl, pr = num(D['Pupil diameter left']), num(D['Pupil diameter right']); vl, vr = num(D['Validity left']), num(D['Validity right'])
    if 'Validity left' in D and D['Validity left'].dtype == object and not np.isfinite(vl).any():
        vl = np.where(D['Validity left'].str.lower().eq('valid'), 0., 4.); vr = np.where(D['Validity right'].str.lower().eq('valid'), 0., 4.)
    pl[vl > 1] = np.nan; pr[vr > 1] = np.nan; pl[pl <= 0] = np.nan; pr[pr <= 0] = np.nan
    gx, gy = num(D['Gaze point X (MCSnorm)']), num(D['Gaze point Y (MCSnorm)']); mt = D['Eye movement type'].fillna('').to_numpy(str)
    gd, mi = num(D['Gaze event duration']), num(D['Eye movement type index']); fx, fy = num(D['Fixation point X (MCSnorm)']), num(D['Fixation point Y (MCSnorm)'])
    ez = np.nanmean(np.c_[num(D['Eye position left Z (DACSmm)']), num(D['Eye position right Z (DACSmm)'])], 1); del D
    out = {}
    for k, g in enumerate(keep):
        if g is None: continue
        a, b, name, dur = g; vid = (sess - 1) * 20 + k + 1; tt = t[a:b] - t[a]; W = int(dur // 4); rows = []
        for w in range(W):
            m = slice(*np.searchsorted(tt, [4 * w, 4 * w + 4])); m = np.arange(a, b)[m]
            ff = window_feats(t[m], pl[m], pr[m], vl[m], vr[m], gx[m], gy[m], mt[m], gd[m], mi[m], fx[m], fy[m], ez[m]); rows.append([ff[x] for x in FEATS])
        R = np.array(rows, np.float32)
        if len(R): R[:, FEATS.index('pupil_rel')] = R[:, 0] - R[0, 0]
        out[f'eyeraw|{vid}'] = R
    return out, info

def run_one(k, fn, n):
    dst = os.path.join(EYE_DIR, os.path.basename(fn)[:-4] + '.npz')
    if os.path.exists(dst): return
    try:
        ts = time.time(); o, info = process(fn)
        np.savez(dst + '.tmp.npz', **o); os.replace(dst + '.tmp.npz', dst)          # empty file = recording without eye data (not re-processed)
        msg = f"[{k}/{n}] {os.path.basename(fn)} {'done' if o else 'SKIPPED (no eye data)'} {(time.time()-ts)/60:.1f} min"
        open(os.path.join(LOGS, 'step2_eye_segments.txt'), 'a', encoding='utf-8').write('\n'.join(info) + '\n')
    except Exception: msg = f"[{k}/{n}] {os.path.basename(fn)} FAILED\n{traceback.format_exc()}"
    print(msg, flush=True); open(os.path.join(LOGS, 'step2_eye.txt'), 'a', encoding='utf-8').write(msg + '\n')
def merge():
    """Per-recording eye features -> one (N, 20) array aligned with the index rows (first min(len) windows of each clip)."""
    arr = np.full((len(_S), len(FEATS)), np.nan, np.float32)
    for fn in sorted(os.listdir(EYE_DIR)):
        if not fn.endswith('.npz') or fn.endswith('.tmp.npz'): continue
        s = int(fn.split('_')[0]); z = np.load(os.path.join(EYE_DIR, fn))
        for k in z.files:
            a = z[k]
            if a.ndim != 2 or not len(a): continue
            rows = np.where((_S == s) & (_V == int(k.split('|')[1])))[0]; T = min(len(rows), len(a)); arr[rows[:T]] = a[:T]
    np.savez(EYERAW, eyeraw=arr); print(f'step 2: {EYERAW} {arr.shape}, windows with eye data {np.isfinite(arr[:, 0]).mean()*100:.1f} %', flush=True)
if __name__ == '__main__':
    from joblib import Parallel, delayed
    files = sorted(os.path.join(RAW_EYE, f) for f in os.listdir(RAW_EYE) if re.fullmatch(r'\d+_\d{8}_\d\.tsv', f))
    if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
    Parallel(n_jobs=min(JOBS, len(files)))(delayed(run_one)(k, f, len(files)) for k, f in enumerate(files, 1))
    print('step 2:', sum(os.path.exists(os.path.join(EYE_DIR, os.path.basename(f)[:-4] + '.npz')) for f in files), '/', len(files), 'recordings ready', flush=True)
    merge()
