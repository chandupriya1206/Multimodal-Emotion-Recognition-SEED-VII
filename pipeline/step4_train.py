"""Step 4 - TabM, leave-one-participant-out (20 folds), one model per input (EEG + eye 652, EEG 620, eye 32).
Per fold (test participant t):
  validation participants: 3 of the other 19 (fixed rotation rule, val_split); training participants: the remaining 16.
  Step 1: train on the 16, evaluate macro-F1 on the 3 validation participants after every epoch, keep the best epoch (patience 15).
  Step 2: retrain from scratch on all 19 for that number of epochs. The test participant is predicted once.
Protocols:
  loso    test participant's 80 clips (clips are seen in training through the other participants - standard SEED-VII LOSO)
  unseen  the 20 clips in config.UNSEEN_CLIPS are removed from training and validation for every fold; test = the test
          participant's windows of those 20 clips only (unseen participant AND unseen clips)
Model: TabM (Gorishniy et al. 2025), 3 blocks x 512, k = 32 members, piecewise-linear embeddings (48 bins fitted on the
training rows only, 16 dims), dropout 0.1, class-weighted cross-entropy, AdamW (lr 2e-3, wd 3e-4), batch 64.
Window probability = mean of the 32 members' softmax; clip probability = mean over its windows.
Seeds: step 1 = 100 + t, step 2 = 200 + t. Resumable; several workers may run in parallel (lock files).
Usage: python step4_train.py <protocol> [inputs, default eeg_eye,eeg,eye] [participants, default 1-20]
-> predictions/<protocol>_<input>_tXX.npz (te = window rows, P = window probabilities, PV = clip probabilities, ...)"""
import os, sys, time, numpy as np, torch
from torch import nn
from sklearn.metrics import f1_score
from config import *
PROTO = sys.argv[1] if len(sys.argv) > 1 else 'loso'; assert PROTO in ('loso', 'unseen'), PROTO
SEL = (sys.argv[2] if len(sys.argv) > 2 else 'eeg_eye,eeg,eye').split(',')
SUBJ = [int(s) for s in sys.argv[3].split(',')] if len(sys.argv) > 3 else SUBJECTS
d = np.load(INDEX); Y = d['y'].astype(np.int64); SUB = d['subj'].astype(int); VID = d['vid'].astype(int)
X = np.load(XFILE); assert X.shape == (len(Y), 652), X.shape
for e, vs in UNSEEN_CLIPS.items():
    for q in vs: assert EMO[int(Y[VID == q][0])] == e, f'clip {q} is not {e}'
from tabm_core import DEV, tabm_fit, tabm_pred, macro_f1_people
from splits import val_split, fold_rows as _fold_rows
def fold_rows(test): return _fold_rows(test, PROTO, SUB, VID)
def run_task(inp, test):
    c = np.arange(652)[INPUTS[inp]]; Xc = lambda r: X[np.ix_(r, c)]; tr, va, src, te = fold_rows(test)
    _, ep = tabm_fit(Xc(tr), Y[tr], EPOCHS, 100 + test, (Xc(va), Y[va], SUB[va]), stage=f'{PROTO} {inp} participant {test} step 1')
    m, _ = tabm_fit(Xc(src), Y[src], ep, 200 + test, stage=f'{PROTO} {inp} participant {test} step 2 ({ep} ep)'); P = tabm_pred(m, Xc(te))
    vv = VID[te]; vids = np.unique(vv)
    return dict(P=P, te=te, vids=vids, vy=np.array([Y[te][vv == q][0] for q in vids]), PV=np.stack([P[vv == q].mean(0) for q in vids]),
                epochs=ep, val_participants=np.array(val_split(test)[1]), n_train=len(src))
if __name__ == '__main__':
    print(f'step 4: protocol {PROTO}, inputs {SEL}, participants {SUBJ}, device {DEV}, TabM 3 x {DBLOCK}, k = {MEMBERS}, epochs <= {EPOCHS}', flush=True)
    tasks = [(i, t) for i in SEL for t in SUBJ]; fp = lambda i, t: os.path.join(PRED, f'{PROTO}_{i}_t{t:02d}.npz')
    import psutil
    def stale(lk):                                    # lock left by a worker that no longer runs
        try: pid = int(open(lk).read().split()[0]); return not psutil.pid_exists(pid)
        except Exception: return time.time() - os.path.getmtime(lk) > 60
    for i, t in tasks:
        f = fp(i, t); lk = f + '.lock'
        if os.path.exists(f): continue
        if os.path.exists(lk) and stale(lk):
            try: os.remove(lk)
            except OSError: pass
        try: fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError: continue
        try:
            if os.path.exists(f): continue           # finished by another worker in the meantime
            t0 = time.time(); o = run_task(i, t); o['sec'] = time.time() - t0; o['acc'] = (o['P'].argmax(1) == Y[o['te']]).mean() * 100
            np.savez(f[:-4] + '.tmp.npz', **{k: np.asarray(v) for k, v in o.items()}); os.replace(f[:-4] + '.tmp.npz', f)    # atomic
            print(f"[{sum(os.path.exists(fp(*x)) for x in tasks)}/{len(tasks)}] {PROTO} {i} participant {t}: window {o['acc']:.2f} % | "
                  f"clip {(o['PV'].argmax(1) == o['vy']).mean()*100:.1f} % | {o['epochs']} epochs | {o['sec']/60:.1f} min", flush=True)
        except Exception:
            import traceback; msg = f'FAILED {PROTO} {i} participant {t}\n{traceback.format_exc()}'; print(msg, flush=True)
            open(os.path.join(LOGS, 'step4_errors.txt'), 'a', encoding='utf-8').write(msg + '\n')
        finally:
            try:
                if os.path.exists(lk) and open(lk).read().split()[0] == str(os.getpid()): os.remove(lk)
            except (OSError, IndexError): pass
    print('step 4 done (this worker)', flush=True)
