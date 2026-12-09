"""Compares this release's outputs with the original experiment folders (seed_embc_v1 / v17 / v29 / v30 under ORIG_ROOT).
Only needed once, by the authors, to show the cleaned code reproduces the paper's pipeline. Each item is skipped if either side is missing.
Usage: python verify_against_original.py [--import-predictions]
  --import-predictions  copies the ORIGINAL predictions (v29 / v30 main runs; v31, v35-v39 experiments) into predictions/ (renamed),
                        so step5_report.py, checks.py, the exp_*.py reports and the analysis scripts reproduce the paper without retraining."""
import os, sys, glob, numpy as np
from config import *
ORIG = os.environ.get('ORIG_ROOT', SEED_ROOT)
V1 = os.path.join(ORIG, 'seed_embc_v1', 'cache', 'seed7_features.npz'); V17 = os.path.join(ORIG, 'seed_embc_v17', 'cache', 'eyeraw_features.npz')
V29X = os.path.join(ORIG, 'seed_embc_v29', 'cache', 'X_v29.npy'); V29F = os.path.join(ORIG, 'seed_embc_v29', 'cache', 'feat_noprep')
V29P = os.path.join(ORIG, 'seed_embc_v29', 'cache', 'tasks_e100_m32_d512'); V30P = os.path.join(ORIG, 'seed_embc_v30', 'cache', 'tasks_e100_m32_d512')
NAME = {'eeg_eye': 'fix62_eye32', 'eeg': 'fix62_eeg', 'eye': 'eye32'}
def both(a, b): return os.path.exists(a) and os.path.exists(b)
if '--import-predictions' in sys.argv:
    n = 0
    for inp, o in NAME.items():
        for t in SUBJECTS:
            for proto, src in [('loso', os.path.join(V29P, f'{o}_v29_t{t:02d}.npz')), ('unseen', os.path.join(V30P, f'{o}_random_t{t:02d}.npz'))]:
                if os.path.exists(src):
                    z = dict(np.load(src)); z['source'] = np.array(src); np.savez(os.path.join(PRED, f'{proto}_{inp}_t{t:02d}.npz'), **z); n += 1
    # experiments (exp_*.py): original task caches -> predictions/exp/<experiment>/<job>_... (same file contents, new names)
    C = lambda v, sub='tasks': os.path.join(ORIG, f'seed_embc_{v}', 'cache', sub)
    MAP = [('supplied', C('v36'), r'sup_(all|eeg|eye)_(t\d\d)\.npz', r'\1_\2.npz'), ('tuning', C('v36'), r'hp_(t\d\d)\.npz', r'final_\1.npz'),
           ('tuning', C('v36'), r'hpval_(.+)_(t\d\d)\.npz', r'val_\1_\2.npz'), ('ablation', C('v38'), r'((alone|drop)_\w+_t\d\d)\.npz', r'\1.npz'),
           ('smoothing', C('v39'), r'paper_all_(t\d\d)\.npz', r'paper_eeg_eye_\1.npz'), ('smoothing', C('v39'), r'paper_(eeg|eye)_(t\d\d)\.npz', r'paper_\1_\2.npz'),
           ('smoothing', C('v39'), r'peeg_all_(t\d\d)\.npz', r'noeye_eeg_eye_\1.npz'), ('smoothing', C('v39'), r'peeg_eye_(t\d\d)\.npz', r'noeye_eye_\1.npz'),
           ('smoothing', C('v31', 'tasks_e100_m32'), r'base_nolds_(t\d\d)\.npz', r'nolds_eeg_eye_\1.npz'),
           ('smoothing', C('v35', 'tasks_e100_m32'), r'clds_(eeg_eye|eeg|eye)_(t\d\d)\.npz', r'causal_\1_\2.npz'),
           ('protocols', C('v37'), r'(\w+_\d\d_\d_(eeg_eye|eeg|eye))\.npz', r'\1.npz')]
    import re, shutil
    for exp, src, pat, rep in MAP:
        if not os.path.isdir(src): print(f'  (not found: {src})'); continue
        dst = os.path.join(PRED, 'exp', exp); os.makedirs(dst, exist_ok=True); k = 0
        for f in sorted(os.listdir(src)):
            if re.fullmatch(pat, f): shutil.copy(os.path.join(src, f), os.path.join(dst, re.sub(pat, rep, f))); k += 1
        print(f'  {exp}: {k} files from {src}'); n += k
    print(f'imported {n} original prediction files into {PRED}'); raise SystemExit
if both(INDEX, V1):
    a, b = np.load(INDEX), np.load(V1)
    for k in ['y', 'subj', 'vid', 'session', 't', 'eye', 'cont']: print(f"index {k:8s}: {'IDENTICAL' if np.array_equal(a[k], b[k]) else 'DIFFERENT'}")
for f in sorted(glob.glob(os.path.join(EYE_DIR, '*.npz'))):
    g = os.path.join(ORIG, 'seed_embc_v17', 'cache', 'eye_feat', os.path.basename(f))
    if os.path.exists(g):
        a, b = np.load(f), np.load(g); same = set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)
        print(f'eye features {os.path.basename(f)}: ' + ('IDENTICAL' if same else 'DIFFERENT'))
if both(EYERAW, V17) and len(glob.glob(os.path.join(EYE_DIR, '*.npz'))) >= 80:
    a, b = np.load(EYERAW)['eyeraw'], np.load(V17)['eyeraw']; print(f"eye raw features (all): {'IDENTICAL' if np.array_equal(a, b, equal_nan=True) else 'max abs diff %.3g' % np.nanmax(np.abs(a - b))}")
for f in sorted(glob.glob(os.path.join(EEG_DIR, '*.npz'))):
    g = os.path.join(V29F, os.path.basename(f))
    if os.path.exists(g):
        a, b = np.load(f), np.load(g); diff = max(float(np.max(np.abs(a[k] - b[k]))) for k in a.files) if set(a.files) == set(b.files) else np.inf
        print(f'EEG features {os.path.basename(f)}: ' + ('IDENTICAL' if diff == 0 else f'max abs diff {diff:.3g}'))
if both(XFILE, V29X):
    a, b = np.load(XFILE), np.load(V29X); print(f"X (652 features): {'IDENTICAL' if np.array_equal(a, b) else 'max abs diff %.3g' % np.abs(a - b).max()}")
d = np.load(INDEX) if os.path.exists(INDEX) else np.load(V1); Y = d['y'].astype(int)
for inp, o in NAME.items():
    for proto, pat in [('loso', os.path.join(V29P, o + '_v29_t{:02d}.npz')), ('unseen', os.path.join(V30P, o + '_random_t{:02d}.npz'))]:
        dl = []
        for t in SUBJECTS:
            f, g = os.path.join(PRED, f'{proto}_{inp}_t{t:02d}.npz'), pat.format(t)
            if both(f, g):
                a, b = np.load(f), np.load(g)
                if 'source' in a.files: continue
                dl.append((a['P'].argmax(1) == Y[a['te']]).mean() * 100 - (b['P'].argmax(1) == Y[b['te']]).mean() * 100)
        if dl: print(f'retrained {proto} {inp}: {len(dl)} participants, accuracy difference vs original mean {np.mean(dl):+.2f}, max |diff| {np.max(np.abs(dl)):.2f} points')
