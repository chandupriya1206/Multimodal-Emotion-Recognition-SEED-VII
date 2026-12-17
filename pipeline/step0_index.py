"""Step 0 - window index: one row per 4-s window of every participant x clip, aligned with the official SEED-VII feature files.
Rows per clip = min(len official DE_LDS, len DE, len official eye features, len continuous ratings) (all four are 4-s windows).
Saves y (emotion 0-6), subj, vid (clip 1-80), session (1-4), t (window index in the clip), eye (official 33 eye features, NaN -> 0),
de_lds (official DE-LDS, 5 bands x 62 channels; used only by exp_supplied_features.py), cont (continuous intensity rating).
Note: missing values in the official eye features are set to 0 here (as in the paper's runs), so the group-mean filling of step 3
does not apply to columns e12-e23. Labels come from the stimulus list (config.LABELS_80), never from the data. -> cache/index.npz"""
import os, numpy as np, scipy.io as sio
from config import *
if os.path.exists(INDEX): print(f'step 0: {INDEX} exists - skipped'); raise SystemExit(0)
A = {k: [] for k in ['eye', 'de_lds', 'cont', 'y', 'subj', 'vid', 'session', 't']}
for s in SUBJECTS:
    e = sio.loadmat(os.path.join(EEG_FEAT, f'{s}.mat')); o = sio.loadmat(os.path.join(EYE_FEAT, f'{s}.mat')); c = sio.loadmat(os.path.join(CONT_DIR, f'{s}.mat'))
    for v in range(1, 81):
        lds, de, eye, cont = e[f'de_LDS_{v}'], e[f'de_{v}'], o[str(v)], np.asarray(c[str(v)], float).ravel()
        T = min(len(lds), len(de), len(eye), len(cont))
        A['eye'].append(np.nan_to_num(eye[:T]).astype(np.float32)); A['de_lds'].append(np.asarray(lds[:T], np.float32)); A['cont'].append(cont[:T].astype(np.float32))
        for k, val in [('y', LABELS_80[v - 1]), ('subj', s), ('vid', v), ('session', (v - 1) // 20 + 1)]: A[k].append(np.full(T, val, np.int16))
        A['t'].append(np.arange(T, dtype=np.int16))
    print(f'participant {s:2d} done', flush=True)
A = {k: np.concatenate(v) for k, v in A.items()}
np.savez_compressed(INDEX, **A); print('saved', INDEX, {k: v.shape for k, v in A.items()})
