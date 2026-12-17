"""Preview of the alternative pipeline in which the eye features are also normalised per participant x session (sensitivity
analysis, Section 2.4). Builds a separate output folder (default outputs_eyesess, never the main one):
  cache/X.npy = main X.npy with the 32 eye columns replaced by cache/X_eye_session.npy (from exp_eye_norm.py check);
  the EEG columns are unchanged, so the EEG-only predictions of the main run are copied instead of retrained.
Then run step4_train.py (loso and unseen, inputs eeg_eye,eye) and step5_report.py with SEED7_OUT pointing to that folder.
Usage:  python make_eyesess.py <target folder>"""
import os, sys, shutil, glob, numpy as np
from config import CACHE, PRED, XFILE, INDEX, EYERAW
dst = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs_eyesess'))
assert os.path.abspath(CACHE) != os.path.join(dst, 'cache'), 'target must differ from the main output folder'
XE = os.path.join(CACHE, 'X_eye_session.npy')
for f in (XFILE, XE, INDEX, EYERAW):
    if not os.path.exists(f): raise SystemExit(f'ERROR: {f} missing (run run_eye_norm.bat first)')
for d in ('cache', 'predictions', 'results', 'logs', 'figures'): os.makedirs(os.path.join(dst, d), exist_ok=True)
out = os.path.join(dst, 'cache', 'X.npy')
if not os.path.exists(out):
    X = np.load(XFILE); E = np.load(XE); assert X.shape[1] == 652 and E.shape == (len(X), 32)
    X[:, 620:652] = E; np.save(out, X); print(f'wrote {out}: EEG columns from {os.path.basename(XFILE)}, eye columns normalised per session')
for f in (INDEX, EYERAW, XFILE[:-4] + '_names.json'):
    t = os.path.join(dst, 'cache', os.path.basename(f))
    if not os.path.exists(t): shutil.copy(f, t)
n = 0
for f in glob.glob(os.path.join(PRED, 'loso_eeg_t*.npz')) + glob.glob(os.path.join(PRED, 'unseen_eeg_t*.npz')):
    t = os.path.join(dst, 'predictions', os.path.basename(f))
    if not os.path.exists(t): shutil.copy(f, t); n += 1
print(f'copied {n} EEG-only prediction files (unchanged by the eye normalisation) -> {dst}')
