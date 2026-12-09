"""Shared helpers for the exp_*.py experiments: data loading, the resumable task loop (several workers may run in parallel; lock
files), saving predictions, and the metrics used by the reports. Predictions go to <OUT>/predictions/exp/<experiment>/<job>_<split>.npz."""
import os, time, numpy as np
from sklearn.metrics import f1_score, recall_score
from config import *

def load_index():
    d = np.load(INDEX)
    return {k: d[k] for k in d.files} | {'Y': d['y'].astype(np.int64), 'SUB': d['subj'].astype(int), 'VID': d['vid'].astype(int), 'SES': d['session'].astype(int)}

def exp_dir(name):
    p = os.path.join(PRED, 'exp', name); os.makedirs(p, exist_ok=True); return p

def clip_outputs(P, te, Y, VID, SUB=None):
    """Clip probabilities = mean of the window probabilities of each participant-clip pair."""
    key = VID[te] if SUB is None else SUB[te] * 100 + VID[te]; q = np.unique(key)
    return dict(pairs=q, vy=np.array([Y[te][key == k][0] for k in q]), PV=np.stack([P[key == k].mean(0) for k in q]))

def run_tasks(tasks, path, work, label=''):
    """tasks: list of keys; path(key) -> output .npz; work(key) -> dict of arrays. Skips finished tasks, uses lock files so that several
    copies of the same script can run in parallel, writes atomically, logs failures to logs/exp_errors.txt."""
    import psutil
    def stale(lk):
        try: return not psutil.pid_exists(int(open(lk).read().split()[0]))
        except Exception: return time.time() - os.path.getmtime(lk) > 60
    for k in tasks:
        f = path(k); lk = f + '.lock'
        if os.path.exists(f): continue
        if os.path.exists(lk) and stale(lk):
            try: os.remove(lk)
            except OSError: pass
        try: fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError: continue
        try:
            if os.path.exists(f): continue
            t0 = time.time(); o = work(k); o['sec'] = time.time() - t0
            np.savez(f[:-4] + '.tmp.npz', **{a: np.asarray(b) for a, b in o.items()}); os.replace(f[:-4] + '.tmp.npz', f)
            print(f"[{sum(os.path.exists(path(x)) for x in tasks)}/{len(tasks)}] {label} {k}: {o['sec'] / 60:.1f} min", flush=True)
        except Exception:
            import traceback; msg = f'FAILED {label} {k}\n{traceback.format_exc()}'; print(msg, flush=True)
            open(os.path.join(LOGS, 'exp_errors.txt'), 'a', encoding='utf-8').write(msg + '\n')
        finally:
            try:
                if os.path.exists(lk) and open(lk).read().split()[0] == str(os.getpid()): os.remove(lk)
            except (OSError, IndexError): pass

def load_pred(f):
    z = np.load(f); o = np.argsort(z['te']); return z['te'][o], z['P'][o]

def late(*Ps):
    """Late fusion: normalised product of the models' window probabilities (= equal-weight sum of log-probabilities)."""
    L = sum(np.log(P + 1e-9) for P in Ps); F = np.exp(L - L.max(1, keepdims=True)); return F / F.sum(1, keepdims=True)

def metrics(te, P, Y, VID, SUB):
    """Window accuracy, macro-F1, balanced accuracy (mean recall), clip accuracy, in %."""
    yt = Y[te]; yp = P.argmax(1); c = clip_outputs(P, te, Y, VID, SUB)
    return np.array([(yp == yt).mean(), f1_score(yt, yp, labels=range(7), average='macro', zero_division=0),
                     recall_score(yt, yp, labels=range(7), average='macro', zero_division=0), (c['PV'].argmax(1) == c['vy']).mean()]) * 100

def paired(a, b):
    """Mean paired difference, 95 % bootstrap CI over participants (10,000 resamples, seed 0), participants better, Wilcoxon p."""
    from scipy.stats import wilcoxon
    g = np.asarray(a) - np.asarray(b); r = np.random.default_rng(0)
    lo, hi = np.percentile(g[r.integers(0, len(g), (10000, len(g)))].mean(1), [2.5, 97.5])
    return g.mean(), lo, hi, int((g > 0).sum()), (wilcoxon(g).pvalue if np.any(g) else 1.)

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); h = np.empty(m); h[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * ps[o])); return h
