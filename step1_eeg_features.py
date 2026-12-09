"""Step 1 - EEG cleaning + 10 measures x 62 channels per 4-s window, per raw recording (label-free).
  0. Load .cnt (1000 Hz), drop M1/M2/ECG/HEO/VEO, 62 standard channels + montage, resample to 500 Hz.
  1. ICA copy: 250 Hz, notch 50/100 Hz, band-pass 1-100 Hz, common average reference; ICA (Picard, extended infomax),
     n_components = min(61, data rank).
  2. ICLabel: remove independent components with P(eye) > 0.5.
  3. Analysis copy: 0.1-70 Hz, notch 50 Hz, 200 Hz, common average reference, ICA from step 1 applied.
  4. Per clip (official triggers), non-overlapping 4-s windows (800 samples):
       DE delta/theta/alpha/beta/gamma (0.5*log(2*pi*e*var) of the band-passed clip), relative theta and alpha power,
       permutation entropy (order 3), Higuchi fractal dimension (kmax 8), alpha power above the 1/f background.
-> cache/eeg_features/<recording>.npz ('<measure>|<clip>' -> (W, 62)) + .json (ICA/ICLabel log). Resumable, parallel.
Ablation without ICA: set SEED7_NO_ICA=1 (run_no_ica.bat) - steps 1-2 are skipped, everything else is identical; output goes to
cache/eeg_features_noica/.
Usage: python step1_eeg_features.py [n_files]   (n_files = process only the first n recordings, quick test)"""
import os, re, sys, csv, json, time, datetime, traceback, numpy as np, scipy.signal as ss
from config import *
EYE_THR = 0.5; JOBS = int(os.environ.get('SEED7_JOBS', 4))
CH = [l.split()[-1] for l in open(LOCS) if l.strip()]
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 14), 'beta': (14, 31), 'gamma': (31, 49)}
MEASURES = [f'DE_{b}' for b in BANDS] + ['relpow_theta', 'relpow_alpha', 'permutation_entropy', 'higuchi_fd', 'periodic_alpha']

def trigger_times(raw, fname, sf):
    """Clip start/end samples from the recording's events; two recordings use the trigger csv (as in the official SEED-VII code)."""
    import mne
    ev, _ = mne.events_from_annotations(raw, verbose=False); t = list(ev[:, 0])
    special = {'14_20221015_1.cnt': '14:25:34', '9_20221111_3.cnt': '14:01:27'}
    if fname in special:
        start = datetime.datetime.strptime(special[fname], '%H:%M:%S'); t = []
        for row in csv.reader(open(os.path.join(SAVE_INFO, fname[:-4] + '_trigger_info.csv'))):
            end = datetime.datetime.strptime(row[1].split(' ')[-1], '%H:%M:%S.%f'); t.append(int(round((end - start).total_seconds() * sf)))
    return t
def window_features(x):
    """x (W, 62, 800) -> relative theta/alpha power, permutation entropy, Higuchi FD, each (W, 62)."""
    W, C, L = x.shape; out = {}
    f, P = ss.welch(x, fs=200, nperseg=400, noverlap=200, axis=-1)
    P = np.maximum(P, 1e-20); tot = P[..., (f >= 1) & (f < 49)].sum(-1)
    for b in ('theta', 'alpha'): lo, hi = BANDS[b]; out[f'relpow_{b}'] = P[..., (f >= lo) & (f < hi)].sum(-1) / tot
    emb = np.stack([x[..., 0:L - 2], x[..., 1:L - 1], x[..., 2:L]], -1); pat = np.argsort(emb, -1)
    code = pat[..., 0] * 9 + pat[..., 1] * 3 + pat[..., 2]; pe = np.zeros((W, C))
    for v in np.unique(code):
        p = (code == v).mean(-1); pe -= np.where(p > 0, p * np.log(p + 1e-12), 0)
    out['permutation_entropy'] = pe / np.log(6)
    kmax = 8; Lk = []
    for k in range(1, kmax + 1):
        lm = []
        for m in range(k):
            idx = np.arange(m, L, k); n = len(idx) - 1
            lm.append(np.abs(np.diff(x[..., idx], axis=-1)).sum(-1) * (L - 1) / (n * k) / k)
        Lk.append(np.mean(lm, 0))
    lk = np.log(np.stack(Lk, -1)); lx = np.log(1.0 / np.arange(1, kmax + 1)); lx = lx - lx.mean()
    out['higuchi_fd'] = ((lk - lk.mean(-1, keepdims=True)) * lx).sum(-1) / (lx ** 2).sum()
    return out
def de_feats(x):
    """x (62, n) one clip at 200 Hz, n multiple of 800 -> DE_<band> (W, 62)."""
    C, n = x.shape; W = n // 800; out = {}
    for b, (lo, hi) in BANDS.items():
        y = ss.sosfiltfilt(ss.butter(4, [lo, hi], btype='band', fs=200, output='sos'), x, axis=1).reshape(C, W, 800)
        out[f'DE_{b}'] = (0.5 * np.log(2 * np.pi * np.e * np.maximum(y.var(-1), 1e-20))).T
    return out
def periodic_alpha(win):
    """win (W, 62, 800) -> mean log10 power above the fitted 1/f line in 8-14 Hz (fit 2-40 Hz without 7-14 Hz)."""
    W, C, _ = win.shape; f, P = ss.welch(win, fs=200, nperseg=400, noverlap=200, axis=-1); P = np.maximum(P, 1e-20)
    fm = (f >= 2) & (f <= 40) & ~((f >= 7) & (f <= 14)); lf = np.log10(f[fm]); A = np.vstack([lf, np.ones_like(lf)]).T
    coef = np.linalg.lstsq(A, np.log10(P[..., fm]).reshape(-1, fm.sum()).T, rcond=None)[0]
    fit = coef[0].reshape(W, C)[..., None] * np.log10(np.maximum(f, .5))[None, None] + coef[1].reshape(W, C)[..., None]
    return (np.log10(P) - fit)[..., (f >= 8) & (f < 14)].mean(-1)

def process(fname):
    import mne
    if not NO_ICA: from mne_icalabel.iclabel import iclabel_label_components
    mne.set_log_level('ERROR'); t0 = time.time(); sess = int(fname[-5])
    raw = mne.io.read_raw_cnt(os.path.join(RAW_EEG, fname), eog=['HEO', 'VEO'], ecg=['ECG'], preload=True, verbose=False)
    raw.drop_channels([c for c in ['M1', 'M2', 'ECG', 'HEO', 'VEO'] if c in raw.ch_names])
    up = {c.upper(): c for c in raw.ch_names}; raw.rename_channels({up[n.upper()]: n for n in CH if up[n.upper()] != n})
    raw.pick(CH); raw.set_montage(mne.channels.read_custom_montage(LOCS)); raw.resample(500)
    if NO_ICA:                       # ablation: identical processing, ICA step left out (analysis copy below unchanged)
        rank, n_ic, excl, P = -1, 0, [], np.zeros((0, 7))
    else:
        A = raw.copy().resample(250); A.notch_filter([50., 100.]); A.filter(1., 100.); A.set_eeg_reference('average', projection=False)
        rank = mne.compute_rank(A, rank=None)['eeg']; n_ic = int(min(61, rank))
        ica = mne.preprocessing.ICA(n_components=n_ic, method='picard', fit_params=dict(extended=True, ortho=False), random_state=0, max_iter='auto')
        ica.fit(A); P = np.asarray(iclabel_label_components(A, ica)); excl = [int(i) for i in np.where(P[:, 2] > EYE_THR)[0]]; del A
    B = raw.copy(); del raw; B.filter(0.1, 70.); B.notch_filter(50.); B.resample(200); B.set_eeg_reference('average', projection=False)
    if NO_ICA: X = B.get_data(picks=CH, units='uV')
    else: ica.exclude = excl; X = ica.apply(B.copy()).get_data(picks=CH, units='uV')
    trig = trigger_times(B, fname, 200); out = {}
    assert len(trig) >= 40, f'{fname}: {len(trig)} events, expected 40 (start + end of 20 clips)'     # first 40 events are used
    assert all(trig[2 * i] < trig[2 * i + 1] for i in range(20)), f'{fname}: clip end before start'
    for i in range(20):
        vid = (sess - 1) * 20 + i + 1; a, b = trig[2 * i], trig[2 * i + 1]; n = (b - a) // 800 * 800; x = X[:, a:a + n]; W = n // 800
        win = x.reshape(62, W, 800).transpose(1, 0, 2); F = window_features(win); F.update(de_feats(x)); F['periodic_alpha'] = periodic_alpha(win)
        for m in MEASURES: out[f'{m}|{vid}'] = np.asarray(F[m], np.float32)
    meta = dict(file=fname, no_ica=NO_ICA, n_events=len(trig), first_samp=int(B.first_samp), rank=int(rank), n_ic=n_ic, eye_thr=EYE_THR, excluded_ics=excl, n_excluded=len(excl),
                iclabel_prob=np.round(P, 4).tolist(), minutes=round((time.time() - t0) / 60, 1))
    return out, meta
def run_one(k, f, n):
    dst = os.path.join(EEG_DIR, f[:-4] + '.npz')
    if os.path.exists(dst): return
    try:
        out, meta = process(f); np.savez(dst[:-4] + '.tmp.npz', **out); os.replace(dst[:-4] + '.tmp.npz', dst); json.dump(meta, open(dst[:-4] + '.json', 'w'), indent=1)
        msg = f"[{k}/{n}] {f} done {meta['minutes']} min | ICs {meta['n_ic']} | eye ICs removed {meta['n_excluded']}"
    except Exception: msg = f'[{k}/{n}] {f} FAILED\n{traceback.format_exc()}'
    print(msg, flush=True); open(os.path.join(LOGS, 'step1_eeg_noica.txt' if NO_ICA else 'step1_eeg.txt'), 'a', encoding='utf-8').write(msg + '\n')
if __name__ == '__main__':
    from joblib import Parallel, delayed
    files = sorted(f for f in os.listdir(RAW_EEG) if re.fullmatch(r'\d+_\d{8}_\d\.cnt', f))
    if len(sys.argv) > 1: files = files[:int(sys.argv[1])]
    print(f"step 1{' (NO ICA)' if NO_ICA else ''}: {len(files)} recordings, {JOBS} in parallel -> {EEG_DIR}", flush=True)
    Parallel(n_jobs=min(JOBS, len(files)))(delayed(run_one)(k, f, len(files)) for k, f in enumerate(files, 1))
    print(f"step 1: {sum(os.path.exists(os.path.join(EEG_DIR, f[:-4] + '.npz')) for f in files)}/{len(files)} recordings ready", flush=True)
