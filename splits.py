"""Fold definitions, shared by step4_train.py and checks.py (one implementation, so the checks test the code that trains)."""
import numpy as np
from config import SUBJECTS, UNSEEN_CLIPS
UNSEEN_IDS = [q for v in UNSEEN_CLIPS.values() for q in v]
def val_split(test):
    """3 validation participants for fold `test`, by a fixed rotation over the other 19; the remaining 16 train."""
    others = [s for s in SUBJECTS if s != test]; off = (test - 1) * 3 % 19; val = [others[(off + i) % 19] for i in range(3)]
    return [s for s in others if s not in val], val
def fold_rows(test, proto, SUB, VID):
    """Row indices (train, validation, retrain = train + validation, test) of fold `test` for protocol 'loso' or 'unseen'."""
    assert proto in ('loso', 'unseen'), proto
    UN = np.isin(VID, UNSEEN_IDS); trs, vas = val_split(test); keep = ~UN if proto == 'unseen' else np.ones(len(SUB), bool)
    tr, va, src = (np.where(np.isin(SUB, g) & keep)[0] for g in (trs, vas, trs + vas))
    te = np.where((SUB == test) & (UN if proto == 'unseen' else True))[0]
    # leakage guards (also run for every fold by checks.py)
    assert test not in trs and test not in vas and not set(trs) & set(vas) and len(trs) == 16 and len(vas) == 3
    assert not (SUB[np.r_[tr, va, src]] == test).any() and (SUB[te] == test).all()
    assert np.array_equal(np.sort(src), np.sort(np.r_[tr, va]))
    if proto == 'unseen': assert not UN[np.r_[tr, va, src]].any() and UN[te].all() and len(np.unique(VID[te])) == len(UNSEEN_IDS)
    return tr, va, src, te
